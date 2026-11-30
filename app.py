"""
Day 6 — Infra Ops Copilot as a production-style web API (FastAPI).

    POST /chat      {"message": "...", "thread_id": optional}   -> answer, or "approval_required"
    POST /approve   {"thread_id": "...", "approve": true|false}  -> resumes the paused graph
    GET  /health    liveness check (for Docker / load balancers)
    GET  /metrics   requests, errors, p50/p95 latency, tokens, estimated cost, guardrail blocks
    GET  /docs      interactive Swagger UI: try every endpoint in the browser

Run:  uvicorn app:app --reload        then open http://127.0.0.1:8000/docs
"""

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import day4_langgraph as agent
from guardrails import check_input, check_output
from observability import Metrics, RateLimiter

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("infra-ops")

METRICS = Metrics()
LIMITER = RateLimiter(limit=20, seconds=60)
STATE = {}                                            # holds the compiled graph


# ---------------------------------------------------------------- count tokens of every LLM call
_original_chat = agent.chat


def tracked_chat(*args, **kwargs):
    resp = _original_chat(*args, **kwargs)
    usage = getattr(resp, "usage", None)
    if usage:
        METRICS.record_tokens(usage.prompt_tokens, usage.completion_tokens)
    return resp


agent.chat = tracked_chat                             # agent_node now reports tokens automatically


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["graph"] = agent.build_graph()              # build once at startup, reuse for every request
    log.info(json.dumps({"event": "startup", "servers": list(agent.FAKE_FLEET)}))
    yield


app = FastAPI(title="Infra Ops Copilot", version="1.0", lifespan=lifespan)


# ---------------------------------------------------------------- middleware: request id, rate limit, timing, logs
@app.middleware("http")
async def observe(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    client = request.client.host if request.client else "unknown"
    route = request.url.path
    start = time.perf_counter()
    if route in ("/chat", "/approve") and not LIMITER.allow(client):
        response = JSONResponse({"detail": "rate limit exceeded, try again in a minute"}, status_code=429)
    else:
        try:
            response = await call_next(request)
        except Exception as e:                        # never leak a stack trace to the client
            log.exception(f"request {request_id} failed")
            response = JSONResponse({"detail": "internal error", "request_id": request_id}, status_code=500)
    ms = (time.perf_counter() - start) * 1000
    METRICS.record_request(route, ms, response.status_code)
    response.headers["X-Request-ID"] = request_id
    log.info(json.dumps({"request_id": request_id, "route": route, "status": response.status_code,
                         "latency_ms": round(ms), "client": client}))       # structured (JSON) logs
    return response


# ---------------------------------------------------------------- request / response schemas
class ChatRequest(BaseModel):
    message: str = Field(..., examples=["Which servers need attention?"])
    thread_id: str | None = Field(None, description="omit to start a new conversation")


class ApproveRequest(BaseModel):
    thread_id: str
    approve: bool


def run_result(thread_id: str) -> dict:
    """Shape the graph's state into an API response: paused for approval, or finished."""
    graph = STATE["graph"]
    config = {"configurable": {"thread_id": thread_id}}
    pending = agent.pending_interrupt(graph, config)
    if pending is not None:
        return {"status": "approval_required", "thread_id": thread_id, "approval": pending["approve"]}
    messages = graph.get_state(config).values["messages"]
    tools_used = []                                   # tool calls made for the latest question
    for m in reversed(messages):
        if m["role"] == "user":
            break
        for c in m.get("tool_calls") or []:
            tools_used.insert(0, c["function"]["name"])
    out = check_output(messages[-1].get("content", ""))
    return {"status": "done", "thread_id": thread_id, "answer": out["text"], "tools_used": tools_used}


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok", "graph_loaded": "graph" in STATE}


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()


@app.post("/chat")
def chat(req: ChatRequest):
    verdict = check_input(req.message)
    if not verdict["ok"]:
        METRICS.record_block(verdict["reason"])
        raise HTTPException(status_code=400, detail=f"blocked: {verdict['reason']}")
    thread_id = req.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    STATE["graph"].invoke({"messages": [{"role": "user", "content": verdict["text"]}]}, config)
    result = run_result(thread_id)
    if verdict["redacted"]:
        result["redacted_from_input"] = verdict["redacted"]
    return result


@app.post("/approve")
def approve(req: ApproveRequest):
    from langgraph.types import Command
    config = {"configurable": {"thread_id": req.thread_id}}
    if agent.pending_interrupt(STATE["graph"], config) is None:
        raise HTTPException(status_code=409, detail="nothing is waiting for approval on this thread")
    STATE["graph"].invoke(Command(resume="yes" if req.approve else "no"), config)
    return run_result(req.thread_id)
