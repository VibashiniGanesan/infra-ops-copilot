"""
Day 2, Hour 7 — Agentic RAG: the agent decides when to search the docs.

    question ──► agent (LLM + tools + memory)
                   ├── list_degraded_servers / get_server_health / get_latest_firmware   (live data)
                   └── search_docs ──► day2_rag.retrieve() over index/                     (documents)

Run:  python day2_agent.py        (run `python day2_rag.py ingest` first)
"""

import json
import time

from day2_rag import TOP_K, load_index, retrieve
from llm import MODEL, client

# ---------------------------------------------------------------- live-data tools (mock fleet API)
FAKE_FLEET = {
    "srv-blade-07": {"health": "degraded", "firmware": "2.81", "issue": "Power Supply 2 failed, redundancy lost"},
    "srv-blade-12": {"health": "ok", "firmware": "2.95", "issue": None},
    "srv-db-02": {"health": "critical", "firmware": "2.95", "issue": "Uncorrectable memory error, Processor 1 DIMM 3"},
    "srv-stor-01": {"health": "degraded", "firmware": "2.90", "issue": "Logical drive 1 degraded, RAID 5, 1 drive failed"},
}
LATEST_FIRMWARE = "2.95"


def get_server_health(server: str) -> dict:
    return FAKE_FLEET.get(server, {"error": f"unknown server {server}"})


def list_degraded_servers() -> dict:
    return {"servers": [name for name, s in FAKE_FLEET.items() if s["health"] != "ok"]}


def get_latest_firmware() -> dict:
    return {"latest": LATEST_FIRMWARE}


def update_firmware(server: str, version: str) -> dict:
    """A WRITE action: changes the fleet. A human must approve it; the LLM cannot approve itself."""
    if server not in FAKE_FLEET:
        return {"error": f"unknown server {server}"}
    if version != LATEST_FIRMWARE:
        return {"error": f"version {version} is not the approved baseline ({LATEST_FIRMWARE})"}
    s = FAKE_FLEET[server]
    print(f"\n  ⚠️  APPROVAL NEEDED: update {server} firmware {s['firmware']} -> {version}"
          f"  (health: {s['health']}, issue: {s['issue']})")
    if input("  Approve? (yes/no): ").strip().lower() not in ("y", "yes"):
        return {"status": "cancelled", "reason": "operator declined"}
    s["firmware"] = version                           # mock: a real system would call the management API
    return {"status": "success", "server": server, "firmware": version}


# ---------------------------------------------------------------- document tool (RAG retrieval)
CHUNKS, VECS = load_index()                           # loaded once at startup


def search_docs(query: str) -> dict:
    """Retrieval only. The agent LLM does the generation, using these passages."""
    hits = retrieve(query, CHUNKS, VECS, k=TOP_K)
    if not hits:
        return {"results": [], "note": "no relevant documentation found"}
    return {"results": [{"source": f"{h['source']} > {h['section']}", "score": h["score"], "text": h["text"]}
                        for h in hits]}


TOOL_IMPLS = {
    "get_server_health": get_server_health,
    "list_degraded_servers": list_degraded_servers,
    "get_latest_firmware": get_latest_firmware,
    "update_firmware": update_firmware,
    "search_docs": search_docs,
}


def _tool(name: str, description: str, params: dict | None = None, required: list | None = None) -> dict:
    """Helper to build a tool description without repeating the JSON boilerplate."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": params or {}, "required": required or []}}}


TOOLS = [
    _tool("get_server_health", "Current health, firmware version and active issue of ONE server.",
          {"server": {"type": "string", "description": "server name, e.g. srv-blade-07"}}, ["server"]),
    _tool("list_degraded_servers", "List every server whose health is not ok."),
    _tool("get_latest_firmware", "Latest approved firmware version."),
    _tool("update_firmware", "Update ONE server's firmware to the approved baseline version. "
                             "The operator is asked to approve before anything changes.",
          {"server": {"type": "string", "description": "server name"},
           "version": {"type": "string", "description": "target version, must be the latest baseline"}},
          ["server", "version"]),
    _tool("search_docs", "Search the runbooks and security documentation. Use for how-to, troubleshooting, "
                         "repair procedures, FIPS/CNSA and compliance questions.",
          {"query": {"type": "string", "description": "a focused search query, e.g. 'replace failed PSU'"}},
          ["query"]),
]

SYSTEM = """You are an infrastructure operations assistant.
- Use the fleet tools for any server status, health or firmware data. Never guess fleet data.
- Use search_docs for procedures, troubleshooting and security/compliance rules, and answer only from what it returns.
- Cite documentation like (psu_runbook.md > Replacement procedure).
- If search_docs finds nothing relevant, say the knowledge base does not cover it.
- For a problem on a specific server, check its status first, then search the docs for the fix.
- Use at most 2 search_docs calls per question; if they don't help, answer with what you have.
- Before update_firmware, check the server's health and mention any active issue to the operator."""

RETRYABLE = {429, 500, 502, 503, 504}


def call_llm(messages: list, retries: int = 3):
    """One LLM call with retries: 429/5xx/network errors are temporary, 4xx errors are not."""
    for attempt in range(retries):
        try:
            return client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS, temperature=0)
        except Exception as e:
            status = getattr(e, "status_code", None)  # None = network error / timeout
            if (status is not None and status not in RETRYABLE) or attempt == retries - 1:
                raise
            wait = 2 ** (attempt + 1)                 # 2s, 4s, 8s ...
            print(f"  [retry {attempt + 1}/{retries - 1}] {status or type(e).__name__}, waiting {wait}s")
            time.sleep(wait)


# ---------------------------------------------------------------- agent loop with memory
def run_agent(question: str, history: list, max_steps: int = 6) -> str:
    history.append({"role": "user", "content": question})
    for step in range(max_steps):
        resp = call_llm(history)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            history.append({"role": "assistant", "content": msg.content})
            return msg.content
        history.append(msg)
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            impl = TOOL_IMPLS.get(call.function.name)
            result = impl(**args) if impl else {"error": f"unknown tool {call.function.name}"}
            shown = {k: v for k, v in result.items() if k != "results"} if "results" in result else result
            extra = f" -> {len(result['results'])} passages" if "results" in result else f" -> {shown}"
            print(f"  [step {step}] {call.function.name}({args}){extra}")
            history.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    return "Stopped: too many steps."


def main():
    history = [{"role": "system", "content": SYSTEM}]
    print(f"Agentic RAG ready | {len(CHUNKS)} doc chunks | servers: {', '.join(FAKE_FLEET)}")
    print("'reset' clears memory, 'q' quits")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("q", "quit", "exit"):
            break
        if not q:
            continue
        if q.lower() == "reset":
            history[:] = history[:1]
            print("  memory cleared")
            continue
        try:
            print("\nAgent:", run_agent(q, history))
        except Exception as e:
            print(f"  [error] {e}")


if __name__ == "__main__":
    main()
