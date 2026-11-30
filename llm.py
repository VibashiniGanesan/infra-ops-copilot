"""
llm.py — shared LLM setup used by every day's code.

One place for the client, model names and embedding helpers, so switching
provider (Gemini / OpenAI / Ollama) is still a .env-only change.
"""

import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("MODEL", "gemini-3.8-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
client = OpenAI(timeout=30, max_retries=1)


def embed(texts: list[str], batch_size: int = 50) -> np.ndarray:
    """Embed a list of texts -> matrix with one row per text.

    Sends texts in batches: providers cap how many inputs one request may contain.
    """
    rows = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        r = client.embeddings.create(model=EMBED_MODEL, input=batch)
        rows.extend(d.embedding for d in r.data)
    return np.array(rows, dtype=np.float32)


def normalize(vecs: np.ndarray) -> np.ndarray:
    """Scale every row to length 1. Afterwards, cosine similarity is just a dot product."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.clip(norms, 1e-12, None)


RETRYABLE = {429, 500, 502, 503, 504}


def chat(messages: list, retries: int = 4, **kwargs):
    """Chat completion with retries: 429/5xx/network errors are temporary, other 4xx are not."""
    import time
    for attempt in range(retries):
        try:
            return client.chat.completions.create(model=MODEL, messages=messages, temperature=0, **kwargs)
        except Exception as e:
            status = getattr(e, "status_code", None)
            if (status is not None and status not in RETRYABLE) or attempt == retries - 1:
                raise
            wait = 2 ** (attempt + 1)
            print(f"  [retry {attempt + 1}] {status or type(e).__name__}, waiting {wait}s")
            time.sleep(wait)
