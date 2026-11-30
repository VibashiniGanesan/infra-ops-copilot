# Databricks notebook source
# MAGIC %md
# MAGIC # Infra Ops Copilot on Databricks
# MAGIC
# MAGIC **Why this design:** Databricks moved its hosted models to **Unity AI Gateway**, and gateway embedding models
# MAGIC are not yet supported for Vector Search managed embeddings. So this version computes embeddings
# MAGIC **inside the notebook** with an open-source model and stores them in **Delta**.
# MAGIC
# MAGIC | Local version | Databricks version |
# MAGIC |---|---|
# MAGIC | `docs/*.md` on disk | Files in a **Unity Catalog Volume** |
# MAGIC | `chunks.json` + `vectors.npy` | ONE **Delta table**: text + metadata + embedding column (versioned, governed) |
# MAGIC | Gemini embeddings | `all-MiniLM-L6-v2` running in the notebook (384-dim) |
# MAGIC | `hybrid.py` BM25 + RRF | Same code, in the notebook |
# MAGIC | Gemini chat | A `system.ai.*` chat model through **Unity AI Gateway** |
# MAGIC | prints + `results/*.json` | **MLflow** traces + experiment runs |
# MAGIC
# MAGIC Run the cells **in order, one at a time**.

# COMMAND ----------

# MAGIC %pip install -q sentence-transformers openai
# MAGIC %restart_python

# COMMAND ----------

# ---------------------------------------------------------------- CONFIG (edit CHAT_MODEL)
CATALOG, SCHEMA, VOLUME = "workspace", "infra_ops", "raw_docs"
CHUNKS_TABLE = f"{CATALOG}.{SCHEMA}.doc_chunks"
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

CHAT_MODEL = "system.ai.PASTE-CHAT-MODEL"     # the chat model whose gateway test printed CHAT OK
EMBED_MODEL = "all-MiniLM-L6-v2"              # open-source, runs on the notebook's CPU
TOP_K = 4
MIN_SCORE = 0.35      # MiniLM cosine scale differs from Gemini's (0.60): tune with the eval below
BM25_MIN = 8.0

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
print("Docs + eval_set.json must be in:", VOLUME_PATH)
print([f.name for f in dbutils.fs.ls(VOLUME_PATH)])

# COMMAND ----------

# MAGIC %md ## 1. Chunk + embed + write ONE Delta table

# COMMAND ----------

import os
import re

import numpy as np
from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    return encoder.encode(texts, normalize_embeddings=True)        # normalized -> cosine = dot product


def split_sections(markdown: str):
    title_match = re.search(r"^# (.+)$", markdown, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Untitled"
    parts = re.split(r"^## (.+)$", markdown, flags=re.MULTILINE)
    return title, [(parts[i].strip(), parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]


def split_long(text: str, max_chars: int = 700):
    if len(text) <= max_chars:
        return [text]
    lines = [l for l in text.split("\n") if l.strip()]
    pieces, current = [], []
    for line in lines:
        if current and len("\n".join(current + [line])) > max_chars:
            pieces.append("\n".join(current))
            current = [current[-1]]
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def find_files(path: str, suffix: str) -> list[str]:
    """All files ending in `suffix` anywhere under `path` (works if you uploaded a docs/ subfolder)."""
    return sorted(os.path.join(root, f) for root, _, files in os.walk(path) for f in files if f.endswith(suffix))


def chunk_folder(path: str) -> list[dict]:
    chunks, seen = [], set()
    for file_path in find_files(path, ".md"):
        name = os.path.basename(file_path)
        if name in seen:                           # same doc uploaded twice (e.g. top level AND docs/)
            continue
        seen.add(name)
        with open(file_path) as f:
            title, sections = split_sections(f.read())
        for heading, body in sections:
            for piece in split_long(body):
                chunks.append({"id": len(chunks), "source": name, "section": heading,
                               "text": f"{title} > {heading}\n{piece}"})
    return chunks


chunks = chunk_folder(VOLUME_PATH)
if not chunks:
    raise ValueError(f"No .md files found under {VOLUME_PATH}. Upload the 8 docs there first. "
                     f"Found: {os.listdir(VOLUME_PATH)}")
vectors = embed([c["text"] for c in chunks])
for c, v in zip(chunks, vectors):
    c["embedding"] = [float(x) for x in v]
    c["embed_model"] = EMBED_MODEL                 # record which model made the vector

df = spark.createDataFrame(chunks, "id LONG, source STRING, section STRING, text STRING, "
                                   "embedding ARRAY<FLOAT>, embed_model STRING")
df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(CHUNKS_TABLE)
spark.sql(f"COMMENT ON TABLE {CHUNKS_TABLE} IS 'Infra Ops Copilot RAG chunks with {EMBED_MODEL} embeddings'")
print(f"{len(chunks)} chunks, {vectors.shape[1]}-dim embeddings -> {CHUNKS_TABLE}")
display(spark.table(CHUNKS_TABLE).drop("embedding"))

# COMMAND ----------

# MAGIC %md ## 2. Load the index from Delta + hybrid search (same code as hybrid.py)

# COMMAND ----------

import math
from collections import Counter

rows = spark.table(CHUNKS_TABLE).orderBy("id").collect()           # the Delta table IS the vector store
CHUNKS = [r.asDict() for r in rows]
assert {c["embed_model"] for c in CHUNKS} == {EMBED_MODEL}, "table built with a different embedding model"
VECS = np.array([c["embedding"] for c in CHUNKS], dtype=np.float32)

STOPWORDS = set("""a an and are as at be but by can do does for from how i if in into is it its of on or
should so that the their then there these this to was what when which why will with you your""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df_ = Counter(t for d in self.docs for t in d)
        self.idf = {t: math.log(1 + (len(docs) - f + 0.5) / (f + 0.5)) for t, f in df_.items()}

    def scores(self, query):
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (tf, n) in enumerate(zip(self.docs, self.lengths)):
            for t in q:
                if t in tf:
                    out[i] += self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * n / self.avg))
        return out


def rrf(rankings, k=60):
    fused = np.zeros(len(rankings[0]))
    for s in rankings:
        for rank, idx in enumerate(np.argsort(-s), 1):
            fused[idx] += 1 / (k + rank)
    return fused


bm25 = BM25([c["text"] for c in CHUNKS])
print(f"Loaded {len(CHUNKS)} chunks from Delta, vectors {VECS.shape}")

# COMMAND ----------

# MAGIC %md ## 3. Traced retrieval + answer (Unity AI Gateway chat model)

# COMMAND ----------

import mlflow
from openai import OpenAI

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
llm = OpenAI(api_key=ctx.apiToken().get(), base_url=f"{ctx.apiUrl().get()}/ai-gateway/mlflow/v1")

RAG_SYSTEM = """You are an infrastructure operations assistant.
Answer ONLY using the numbered context passages provided.
- Cite the passages you used like [1] or [2][3].
- If the context does not contain the answer, reply exactly: "I don't have that in the knowledge base."
- Do not add facts from your own knowledge. Be concise."""


@mlflow.trace(span_type="RETRIEVER")
def retrieve(question: str, mode: str = "hybrid", k: int = TOP_K) -> list[dict]:
    cos = VECS @ embed([question])[0]
    kw = bm25.scores(question)
    relevant = {"vector": cos.max() >= MIN_SCORE, "bm25": kw.max() >= BM25_MIN,
                "hybrid": cos.max() >= MIN_SCORE or kw.max() >= BM25_MIN}[mode]
    if not relevant:
        return []
    ranking = {"vector": cos, "bm25": kw, "hybrid": rrf([cos, kw])}[mode]
    return [{"source": CHUNKS[i]["source"], "section": CHUNKS[i]["section"], "text": CHUNKS[i]["text"],
             "cosine": round(float(cos[i]), 3), "bm25": round(float(kw[i]), 2)} for i in np.argsort(-ranking)[:k]]


@mlflow.trace(span_type="CHAIN")
def answer(question: str, mode: str = "hybrid") -> dict:
    hits = retrieve(question, mode)
    if not hits:
        return {"answer": "I don't have that in the knowledge base.", "sources": []}
    context = "\n\n".join(f"[{n}] ({h['source']} > {h['section']})\n{h['text']}" for n, h in enumerate(hits, 1))
    resp = llm.chat.completions.create(
        model=CHAT_MODEL, temperature=0,
        messages=[{"role": "system", "content": RAG_SYSTEM},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}])
    return {"answer": resp.choices[0].message.content,
            "sources": [f"{h['source']} > {h['section']} (cos {h['cosine']})" for h in hits]}


for q in ["Is RSA 2048 allowed under CNSA?", "What is the capital of France?"]:
    out = answer(q)
    print(f"\nQ: {q}\nA: {out['answer']}\n   {out['sources']}")
# Click the trace(s) under this cell: RETRIEVER span -> LLM call, with inputs, outputs and timings

# COMMAND ----------

# MAGIC %md ## 4. Evaluate vector vs BM25 vs hybrid, one MLflow run each

# COMMAND ----------

import json

eval_files = find_files(VOLUME_PATH, "eval_set.json")
if not eval_files:
    raise ValueError(f"eval_set.json not found under {VOLUME_PATH}. Upload it to the volume.")
with open(eval_files[0]) as f:
    EVALS = json.load(f)


def evaluate(mode: str) -> dict:
    ranks, refused_ok, n_refuse = [], 0, 0
    for e in EVALS:
        hits = retrieve(e["question"], mode)
        if e["type"] == "refuse":
            n_refuse += 1
            refused_ok += not hits
            continue
        found = [f"{h['source']} > {h['section']}" for h in hits]
        ranks.append(next((i for i, s in enumerate(found, 1) if s in e["expected_sources"]), None))
    n = len(ranks)
    return {"hit_rate": sum(r is not None for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n,
            "refusal_accuracy": refused_ok / n_refuse}


user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/infra-ops-copilot")
for mode in ["vector", "bm25", "hybrid"]:
    with mlflow.start_run(run_name=f"retrieval-{mode}"):
        mlflow.log_params({"mode": mode, "top_k": TOP_K, "embed_model": EMBED_MODEL, "chunk_size": 700,
                           "min_score": MIN_SCORE, "bm25_min": BM25_MIN, "n_questions": len(EVALS)})
        m = evaluate(mode)
        mlflow.log_metrics(m)
        print(f"{mode:7} hit_rate={m['hit_rate']:.0%}  mrr={m['mrr']:.2f}  refusals={m['refusal_accuracy']:.0%}")
print("\nExperiments (left sidebar) > infra-ops-copilot > select runs > Compare")

# COMMAND ----------

# MAGIC %md ## 5. Delta extras: history and time travel

# COMMAND ----------

display(spark.sql(f"DESCRIBE HISTORY {CHUNKS_TABLE}"))      # every write is a version
# Read an older version:  spark.read.option("versionAsOf", 0).table(CHUNKS_TABLE)
