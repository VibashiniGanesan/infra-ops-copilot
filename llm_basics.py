"""
LLM fundamentals for the Infra Ops Copilot: calls, structured output, tools, async, embeddings.

Setup:
    python -m venv .venv && source .venv/bin/activate     (Windows: .venv\\Scripts\\activate)
    pip install openai pydantic python-dotenv numpy
    echo "OPENAI_API_KEY=sk-..." > .env

Run one section at a time:
    python llm_basics.py basic
    python llm_basics.py structured             (reads sample_logs.txt)
    python llm_basics.py tools
    python llm_basics.py stream
    python llm_basics.py async
    python llm_basics.py embed
    python llm_basics.py cli        <- combined assistant
"""

import asyncio
import json
import os
import sys
import time

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

from Day1LLM.validate import PROMPT_RULES, Incident, parse_incident   # schemas live in validate.py

load_dotenv()
MODEL = os.getenv("MODEL", "gemini-3.8-flash")       # real value comes from .env
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
LOG_FILE = os.getenv("LOG_FILE", "sample_logs.txt")
client = OpenAI(timeout=30, max_retries=1)           # fail fast instead of a 10-minute "hang"
aclient = AsyncOpenAI(timeout=30, max_retries=1)


# ---------------------------------------------------------------- Basic calls and prompting
def basic():
    """Roles, temperature, token usage. Try temperature 0 vs 1.2 and compare."""
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "You are a senior datacenter infrastructure engineer. Be concise."},
            {"role": "user", "content": "Explain what a BMC/iLO does in 3 bullet points."},
        ],
    )
    print(resp.choices[0].message.content)
    u = resp.usage
    print(f"\n[tokens] prompt={u.prompt_tokens} completion={u.completion_tokens} total={u.total_tokens}")


# ---------------------------------------------------------------- Structured output
SYSTEM_PROMPT = (
    "Extract an incident from the log line. Reply ONLY with JSON matching this schema: "
    f"{json.dumps(Incident.model_json_schema())}\n{PROMPT_RULES}"
)


def load_logs(path: str = LOG_FILE) -> list[str]:
    """Read log lines from a text file, skipping blank lines."""
    try:
        with open(path) as f:
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Log file not found: {path}")
        return []


def structured(log_line: str) -> Incident | None:
    """Send ONE log line to the LLM and validate the JSON it returns."""
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": log_line},
        ],
    )
    incident = parse_incident(resp.choices[0].message.content)   # None if validation failed
    if incident:
        print(incident.model_dump_json(indent=2))
    return incident


def structured_all(path: str = LOG_FILE):
    """Run every line of the log file through structured() and print a summary."""
    lines = load_logs(path)
    valid = 0
    for i, line in enumerate(lines, 1):
        print(f"\n[{i}/{len(lines)}] >>> {line}")
        try:
            if structured(line):
                valid += 1
        except Exception as e:                    # API error on one line shouldn't stop the batch
            print(f"  [api error] {e}")
        time.sleep(1)                             # stay under free-tier rate limits
    print(f"\nValid JSON: {valid}/{len(lines)}  (now check each result by hand for correctness)")


# ---------------------------------------------------------------- Tool calling
# Mock infra API — the LangGraph agent (agent_graph.py) uses the same tools.
FAKE_FLEET = {
    "srv-blade-07": {"health": "degraded", "firmware": "2.81", "issue": "PSU 2 failed"},
    "srv-blade-12": {"health": "ok", "firmware": "2.95", "issue": None},
}
LATEST_FIRMWARE = "2.95"


def get_server_health(server: str) -> dict:
    return FAKE_FLEET.get(server, {"error": f"unknown server {server}"})


def get_latest_firmware() -> dict:
    return {"latest": LATEST_FIRMWARE}


TOOL_IMPLS = {"get_server_health": get_server_health, "get_latest_firmware": get_latest_firmware}
TOOLS = [
    {"type": "function", "function": {
        "name": "get_server_health",
        "description": "Get health status, firmware version and current issue of a server",
        "parameters": {"type": "object",
                       "properties": {"server": {"type": "string", "description": "server name, e.g. srv-blade-07"}},
                       "required": ["server"]}}},
    {"type": "function", "function": {
        "name": "get_latest_firmware",
        "description": "Get the latest available firmware version",
        "parameters": {"type": "object", "properties": {}}}},
]


def run_with_tools(question: str, max_steps: int = 5) -> str:
    """The core agent loop: LLM decides -> we execute tool -> feed result back -> repeat."""
    messages = [
        {"role": "system", "content": "You are an infra ops assistant. Use tools for any fleet data; never guess."},
        {"role": "user", "content": question},
    ]
    for step in range(max_steps):
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS, temperature=0)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content
        messages.append(msg)
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            result = TOOL_IMPLS[call.function.name](**args)
            print(f"  [step {step}] tool {call.function.name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    return "Stopped: too many steps"


def tools():
    """Ask the agent questions interactively. Type 'q' to quit."""
    print("Infra agent ready. Servers: " + ", ".join(FAKE_FLEET) + "   ('q' to quit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue
        try:
            print("Agent:", run_with_tools(question))
        except Exception as e:                    # API error shouldn't kill the session
            print(f"  [api error] {e}")


# ---------------------------------------------------------------- Streaming
def stream():
    s = client.chat.completions.create(
        model=MODEL, stream=True,
        messages=[{"role": "user", "content": "Explain FIPS 140-3 in 5 short lines."}],
    )
    for chunk in s:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()


# ---------------------------------------------------------------- Async with rate limiting
async def classify(log: str, sem: asyncio.Semaphore, retries: int = 3) -> str:
    async with sem:                                   # limit concurrency -> respect rate limits
        for attempt in range(retries):
            try:
                r = await aclient.chat.completions.create(
                    model=MODEL, temperature=0,
                    messages=[{"role": "user",
                               "content": f"Severity (low/medium/high/critical) only, one word: {log}"}],
                )
                return f"{r.choices[0].message.content.strip():9} | {log}"
            except Exception as e:                    # exponential backoff
                await asyncio.sleep(2 ** attempt)
                err = e
        return f"FAILED    | {log} ({err})"


async def run_async(path: str = LOG_FILE, concurrency: int = 3):
    logs = load_logs(path)                            # same file as `structured`
    if not logs:
        return
    sem = asyncio.Semaphore(concurrency)
    t = time.perf_counter()
    results = await asyncio.gather(*(classify(l, sem) for l in logs))
    print("\n".join(results))
    print(f"\n{len(logs)} calls in {time.perf_counter() - t:.1f}s with concurrency={concurrency}")


# ---------------------------------------------------------------- Embeddings
DOCS_FILE = os.getenv("DOCS_FILE", "sample_docs.txt")


def embed(texts: list[str]) -> np.ndarray:
    """Turn a list of texts into a matrix: one vector (row) per text."""
    r = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([d.embedding for d in r.data])


def cosine_scores(doc_vecs: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Cosine similarity of the query vector against every document vector."""
    return doc_vecs @ q / (np.linalg.norm(doc_vecs, axis=1) * np.linalg.norm(q))


def embed_demo(k: int = 3):
    """Embed every doc ONCE, then answer as many questions as you like."""
    docs = load_logs(DOCS_FILE)                       # same reader: one doc per line
    if not docs:
        return
    print(f"Embedding {len(docs)} docs with {EMBED_MODEL}...")
    doc_vecs = embed(docs)                            # the expensive part, done once
    print(f"Indexed {len(docs)} docs ({doc_vecs.shape[1]}-dimensional vectors). 'q' to quit.")
    while (query := input("\nSearch: ").strip()).lower() not in ("q", "quit", "exit"):
        if not query:
            continue
        scores = cosine_scores(doc_vecs, embed([query])[0])
        print(f' Scores: {scores}')
        if scores.max() < 0.60:
            print("  No relevant docs found.")
            continue
        for i in np.argsort(-scores)[:k]:             # highest score first
            print(f"  {scores[i]:.3f}  {docs[i]}")


# ---------------------------------------------------------------- Combined CLI
def cli():
    print("Infra Ops Assistant. Paste a log line, or ask about srv-blade-07/12. 'q' to quit.")
    while (q := input("\n> ").strip()).lower() != "q":
        if "iLO:" in q:
            structured(q)
        else:
            print(run_with_tools(q))


if __name__ == "__main__":
    # optional 2nd argument = a different log file, e.g.  python llm_basics.py structured my_logs.txt
    log_path = sys.argv[2] if len(sys.argv) > 2 else LOG_FILE
    sections = {"basic": basic, "structured": lambda: structured_all(log_path), "tools": tools,
                "stream": stream, "async": lambda: asyncio.run(run_async(log_path, int(os.getenv("CONCURRENCY", "3")))), "embed": embed_demo, "cli": cli}
    sections.get(sys.argv[1] if len(sys.argv) > 1 else "basic", basic)()