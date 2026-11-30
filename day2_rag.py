"""
Day 2 — RAG (Retrieval-Augmented Generation) from scratch.

Pipeline:
    INGEST (once):   docs/*.md -> chunks -> embeddings -> index/ (saved to disk)
    QUERY (always):  question -> embed -> top-k similar chunks -> prompt with context -> LLM -> cited answer

Commands:
    python day2_rag.py ingest     build the index from docs/
    python day2_rag.py chunks     inspect how the docs were split
    python day2_rag.py search     retrieval only: see which chunks a question finds
    python day2_rag.py ask        full RAG: cited answers to your questions

No extra installs: the "vector database" is a numpy matrix + a JSON file.
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from llm import EMBED_MODEL, MODEL, client, embed, normalize

DOCS_DIR = Path(os.getenv("DOCS_DIR", "docs"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", "index"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))      # max characters per chunk
TOP_K = int(os.getenv("TOP_K", "4"))                  # chunks sent to the LLM
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.60"))     # relevance threshold


# =============================================================== 1. LOAD + CHUNK
def split_sections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a markdown doc into (title, [(section heading, section text), ...]) using its headings."""
    title_match = re.search(r"^# (.+)$", markdown, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Untitled"
    parts = re.split(r"^## (.+)$", markdown, flags=re.MULTILINE)
    # re.split with a capture group gives: [text before first ##, heading1, body1, heading2, body2, ...]
    sections = [(parts[i].strip(), parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]
    return title, sections


def split_long(text: str, max_chars: int) -> list[str]:
    """Split text longer than max_chars on paragraph/line boundaries, carrying one line of overlap."""
    if len(text) <= max_chars:
        return [text]
    lines = [l for l in text.split("\n") if l.strip()]
    pieces, current = [], []
    for line in lines:
        if current and len("\n".join(current + [line])) > max_chars:
            pieces.append("\n".join(current))
            current = [current[-1]]                    # overlap: repeat the last line in the next piece
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_docs(docs_dir: Path = DOCS_DIR, max_chars: int = CHUNK_SIZE) -> list[dict]:
    """Every chunk = text + metadata (where it came from), so answers can cite sources."""
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        title, sections = split_sections(path.read_text())
        for heading, body in sections:
            for piece in split_long(body, max_chars):
                chunks.append({
                    "id": len(chunks),
                    "source": path.name,
                    "title": title,
                    "section": heading,
                    # contextual header: the chunk "knows" what doc and section it belongs to
                    "text": f"{title} > {heading}\n{piece}",
                })
    return chunks


# =============================================================== 2. EMBED + STORE
def ingest():
    chunks = chunk_docs()
    if not chunks:
        print(f"No .md files found in {DOCS_DIR}/")
        return
    print(f"{len(chunks)} chunks from {len({c['source'] for c in chunks})} docs. Embedding with {EMBED_MODEL}...")
    vecs = normalize(embed([c["text"] for c in chunks]))
    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", vecs)
    (INDEX_DIR / "chunks.json").write_text(json.dumps(
        {"embed_model": EMBED_MODEL, "chunks": chunks}, indent=2))
    print(f"Saved index to {INDEX_DIR}/ : vectors {vecs.shape}, chunks.json")


def load_index() -> tuple[list[dict], np.ndarray]:
    meta_path, vec_path = INDEX_DIR / "chunks.json", INDEX_DIR / "vectors.npy"
    if not meta_path.exists() or not vec_path.exists():
        sys.exit("No index found. Run:  python day2_rag.py ingest")
    meta = json.loads(meta_path.read_text())
    if meta["embed_model"] != EMBED_MODEL:            # vectors from different models are NOT comparable
        sys.exit(f"Index built with {meta['embed_model']} but EMBED_MODEL is {EMBED_MODEL}. Re-run ingest.")
    return meta["chunks"], np.load(vec_path)


# =============================================================== 3. RETRIEVE
def retrieve(question: str, chunks: list[dict], vecs: np.ndarray,
             k: int = TOP_K, min_score: float = MIN_SCORE) -> list[dict]:
    q = normalize(embed([question]))[0]
    scores = vecs @ q                                 # vectors are normalized -> dot product = cosine
    top = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": round(float(scores[i]), 3)} for i in top if scores[i] >= min_score]


# =============================================================== 4. GENERATE
RAG_SYSTEM = """You are an infrastructure operations assistant.
Answer ONLY using the numbered context passages provided.
- Cite the passages you used like [1] or [2][3], right after the sentence they support.
- If the context does not contain the answer, reply exactly: "I don't have that in the knowledge base."
- Do not add facts from your own knowledge. Be concise; use numbered steps for procedures."""


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(f"[{n}] ({h['source']} > {h['section']})\n{h['text']}"
                          for n, h in enumerate(hits, 1))
    return f"Context:\n{context}\n\nQuestion: {question}"


def answer(question: str, chunks: list[dict], vecs: np.ndarray) -> tuple[str, list[dict]]:
    hits = retrieve(question, chunks, vecs)
    if not hits:                                      # nothing relevant: don't even call the LLM
        return "I don't have that in the knowledge base.", []
    resp = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": RAG_SYSTEM},
                  {"role": "user", "content": build_prompt(question, hits)}],
    )
    return resp.choices[0].message.content, hits


# =============================================================== CLI
def ask_loop(show_answer: bool = True):
    chunks, vecs = load_index()
    mode = "Ask" if show_answer else "Search"
    print(f"{len(chunks)} chunks loaded | top_k={TOP_K} min_score={MIN_SCORE} | 'q' to quit")
    while (q := input(f"\n{mode}: ").strip()).lower() not in ("q", "quit", "exit"):
        if not q:
            continue
        try:
            if show_answer:
                text, hits = answer(q, chunks, vecs)
                print(f"\n{text}")
            else:
                hits = retrieve(q, chunks, vecs, min_score=0)   # show everything, judge the scores yourself
            if hits:
                print("\nSources:")
                for n, h in enumerate(hits, 1):
                    print(f"  [{n}] {h['score']:.3f}  {h['source']} > {h['section']}")
        except Exception as e:
            print(f"  [error] {e}")


def show_chunks():
    for c in chunk_docs():
        print(f"\n--- chunk {c['id']} | {c['source']} | {len(c['text'])} chars ---\n{c['text']}")


if __name__ == "__main__":
    commands = {"ingest": ingest, "chunks": show_chunks,
                "search": lambda: ask_loop(show_answer=False), "ask": ask_loop}
    cmd = sys.argv[1] if len(sys.argv) > 1 else "ask"
    if cmd not in commands:
        sys.exit(f"Unknown command '{cmd}'. Use one of: {', '.join(commands)}")
    commands[cmd]()
