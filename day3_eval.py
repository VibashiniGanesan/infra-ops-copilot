"""
Day 3 — Measure RAG quality, then improve it with hybrid search.

    python day3_eval.py retrieval            hit rate + MRR for vector vs BM25 vs hybrid (1 embedding call)
    python day3_eval.py answers hybrid       generate answers + LLM-as-judge scores (about 2 LLM calls per question)
    python day3_eval.py compare              type a question, see how each search mode ranks it

Needs the Day 2 index:  python day2_rag.py ingest
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from day2_rag import RAG_SYSTEM, TOP_K, MIN_SCORE, build_prompt, load_index
from hybrid import Retriever
from llm import chat, embed, normalize

EVAL_FILE = Path(os.getenv("EVAL_FILE", "eval_set.json"))
RESULTS_DIR = Path("results")
REFUSAL = "I don't have that in the knowledge base."
MODES = ["vector", "bm25", "hybrid"]
CALL_DELAY = float(os.getenv("CALL_DELAY", "2"))      # seconds between LLM calls (free-tier rate limits)


def load_eval() -> list[dict]:
    return json.loads(EVAL_FILE.read_text())


def setup():
    chunks, vecs = load_index()
    evals = load_eval()
    q_vecs = normalize(embed([e["question"] for e in evals]))   # ALL questions in one call, reused by every mode
    return Retriever(chunks, vecs), evals, q_vecs


def source_of(hit: dict) -> str:
    return f"{hit['source']} > {hit['section']}"


# =============================================================== 1. RETRIEVAL METRICS
def first_relevant_rank(hits: list[dict], expected: list[str]) -> int | None:
    """1-based rank of the first retrieved chunk that is an expected source, or None if missed."""
    for rank, h in enumerate(hits, 1):
        if source_of(h) in expected:
            return rank
    return None


def eval_retrieval():
    retriever, evals, q_vecs = setup()
    summary = {}
    print(f"\n{'id':4} {'type':10} " + " ".join(f"{m:>8}" for m in MODES) + "   question")
    rows = {m: [] for m in MODES}
    for e, qv in zip(evals, q_vecs):
        cells = []
        for m in MODES:
            hits = retriever.search(e["question"], mode=m, k=TOP_K, min_score=MIN_SCORE, q_vec=qv)
            if e["type"] == "refuse":
                ok = not hits                                  # correct = nothing retrieved
                rows[m].append({"refuse": True, "ok": ok})
                cells.append("refused" if ok else "LEAKED")
            else:
                rank = first_relevant_rank(hits, e["expected_sources"])
                rows[m].append({"refuse": False, "rank": rank, "type": e["type"]})
                cells.append(f"rank {rank}" if rank else "MISS")
        print(f"{e['id']:4} {e['type']:10} " + " ".join(f"{c:>8}" for c in cells) + f"   {e['question'][:45]}")

    print(f"\n{'mode':8} {'hit@' + str(TOP_K):>7} {'MRR':>6} {'refusals':>9}")
    for m in MODES:
        answerable = [r for r in rows[m] if not r["refuse"]]
        refuse = [r for r in rows[m] if r["refuse"]]
        hit = sum(r["rank"] is not None for r in answerable) / len(answerable)
        mrr = sum(1 / r["rank"] for r in answerable if r["rank"]) / len(answerable)
        ref = sum(r["ok"] for r in refuse)
        summary[m] = {"hit_rate": round(hit, 3), "mrr": round(mrr, 3), "refusals": f"{ref}/{len(refuse)}"}
        print(f"{m:8} {hit:7.0%} {mrr:6.2f} {ref:>5}/{len(refuse)}")

    print("\nBy question type (hit rate):")
    for t in sorted({r["type"] for r in rows["vector"] if not r["refuse"]}):
        line = []
        for m in MODES:
            sub = [r for r in rows[m] if not r["refuse"] and r["type"] == t]
            line.append(f"{m} {sum(r['rank'] is not None for r in sub)}/{len(sub)}")
        print(f"  {t:11} " + "   ".join(line))

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "retrieval.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {RESULTS_DIR}/retrieval.json")


# =============================================================== 2. ANSWER QUALITY (LLM-as-judge)
JUDGE_SYSTEM = """You grade answers from a documentation assistant. Reply ONLY with JSON:
{"correct": true|false, "faithful": true|false, "reason": "<one short sentence>"}
- correct: the answer states the key facts of the EXPECTED answer and does not contradict it.
  Extra relevant detail is fine; a missing minor detail is fine; a wrong or missing key fact is not.
- faithful: every claim in the answer is supported by the CONTEXT passages (no outside facts)."""


def generate(question: str, hits: list[dict]) -> str:
    if not hits:
        return REFUSAL
    resp = chat([{"role": "system", "content": RAG_SYSTEM},
                 {"role": "user", "content": build_prompt(question, hits)}])
    return resp.choices[0].message.content.strip()


def judge(e: dict, answer: str, hits: list[dict]) -> dict:
    if e["type"] == "refuse":                          # no LLM needed: did it refuse?
        ok = REFUSAL.lower() in answer.lower()
        return {"correct": ok, "faithful": ok, "reason": "refused" if ok else "answered an out-of-scope question"}
    if REFUSAL.lower() in answer.lower():
        return {"correct": False, "faithful": True, "reason": "refused an answerable question"}
    context = "\n\n".join(f"[{n}] {h['text']}" for n, h in enumerate(hits, 1))
    resp = chat([{"role": "system", "content": JUDGE_SYSTEM},
                 {"role": "user", "content": f"QUESTION: {e['question']}\n\nEXPECTED: {e['expected_answer']}\n\n"
                                             f"CONTEXT:\n{context}\n\nANSWER: {answer}"}],
                response_format={"type": "json_object"})
    try:
        return json.loads(resp.choices[0].message.content)
    except json.JSONDecodeError:
        return {"correct": False, "faithful": False, "reason": "judge returned invalid JSON"}


def eval_answers(mode: str = "hybrid"):
    retriever, evals, q_vecs = setup()
    results = []
    for e, qv in zip(evals, q_vecs):
        hits = retriever.search(e["question"], mode=mode, k=TOP_K, min_score=MIN_SCORE, q_vec=qv)
        answer = generate(e["question"], hits)
        if hits:
            time.sleep(CALL_DELAY)
        verdict = judge(e, answer, hits)
        if e["type"] != "refuse" and hits:
            time.sleep(CALL_DELAY)
        mark = "OK " if verdict.get("correct") and verdict.get("faithful") else "BAD"
        print(f"{mark} {e['id']} correct={verdict.get('correct')!s:5} faithful={verdict.get('faithful')!s:5} "
              f"| {verdict.get('reason', '')[:70]}")
        results.append({**e, "mode": mode, "answer": answer,
                        "sources": [source_of(h) for h in hits], **verdict})

    n = len(results)
    correct = sum(bool(r.get("correct")) for r in results)
    faithful = sum(bool(r.get("faithful")) for r in results)
    print(f"\n[{mode}] correct {correct}/{n} ({correct / n:.0%})   faithful {faithful}/{n} ({faithful / n:.0%})")
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"answers_{mode}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved {out}  (open it to read every answer and the judge's reason)")


# =============================================================== 3. INTERACTIVE COMPARE
def compare():
    chunks, vecs = load_index()
    retriever = Retriever(chunks, vecs)
    print("Type a question to see the top results of each mode. 'q' to quit.")
    while (q := input("\nQuestion: ").strip()).lower() not in ("q", "quit", "exit"):
        if not q:
            continue
        qv = normalize(embed([q]))[0]
        for m in MODES:
            hits = retriever.search(q, mode=m, k=3, min_score=MIN_SCORE, q_vec=qv)
            print(f"  {m}:")
            if not hits:
                print("    (nothing passed the relevance gate)")
            for h in hits:
                print(f"    cos {h['score']:.3f}  bm25 {h['bm25']:5.1f}  {source_of(h)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "retrieval"
    if cmd == "retrieval":
        eval_retrieval()
    elif cmd == "answers":
        eval_answers(sys.argv[2] if len(sys.argv) > 2 else "hybrid")
    elif cmd == "compare":
        compare()
    else:
        sys.exit("Use: retrieval | answers [vector|bm25|hybrid] | compare")
