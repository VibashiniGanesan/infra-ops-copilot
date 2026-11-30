"""
observability.py — in-process metrics: request count, errors, latency percentiles, tokens and estimated cost.

In production these would be exported to Prometheus/Grafana, CloudWatch or MLflow; the ideas are the same.
"""

import os
import threading
import time
from collections import defaultdict, deque

# Set these to your model's real prices (USD per 1M tokens). Free tier = 0.
PRICE_IN = float(os.getenv("PRICE_PER_M_INPUT", "0.10"))
PRICE_OUT = float(os.getenv("PRICE_PER_M_OUTPUT", "0.40"))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(p / 100 * (len(s) - 1))))
    return s[k]


class Metrics:
    def __init__(self, window: int = 1000):
        self.lock = threading.Lock()                  # endpoints run in a thread pool: guard shared counters
        self.requests = defaultdict(int)
        self.errors = defaultdict(int)
        self.latency_ms = defaultdict(lambda: deque(maxlen=window))   # keep the most recent N per route
        self.llm_calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.blocked = defaultdict(int)               # guardrail blocks by reason

    def record_request(self, route: str, ms: float, status: int):
        with self.lock:
            self.requests[route] += 1
            self.latency_ms[route].append(ms)
            if status >= 500:
                self.errors[route] += 1

    def record_tokens(self, prompt: int, completion: int):
        with self.lock:
            self.llm_calls += 1
            self.tokens_in += prompt or 0
            self.tokens_out += completion or 0

    def record_block(self, reason: str):
        with self.lock:
            self.blocked[reason] += 1

    def snapshot(self) -> dict:
        with self.lock:
            cost = self.tokens_in / 1e6 * PRICE_IN + self.tokens_out / 1e6 * PRICE_OUT
            routes = {r: {"requests": self.requests[r], "errors": self.errors[r],
                          "p50_ms": round(percentile(list(self.latency_ms[r]), 50)),
                          "p95_ms": round(percentile(list(self.latency_ms[r]), 95))}
                      for r in self.requests}
            return {"routes": routes, "llm_calls": self.llm_calls, "tokens_in": self.tokens_in,
                    "tokens_out": self.tokens_out, "estimated_cost_usd": round(cost, 6),
                    "guardrail_blocks": dict(self.blocked)}


class RateLimiter:
    """Sliding window: at most `limit` requests per `seconds` per client."""

    def __init__(self, limit: int = 20, seconds: int = 60):
        self.limit, self.seconds = limit, seconds
        self.hits = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.hits[client]
            while q and now - q[0] > self.seconds:     # forget requests older than the window
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True
