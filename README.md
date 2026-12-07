# Infra Ops Copilot

**An agentic RAG assistant for datacenter operations.** Engineers ask questions in plain English; the agent checks live server health through tool calls, retrieves the right runbook or FIPS/CNSA compliance rule with hybrid search, answers with citations, and pauses for human approval before any change to the fleet.

Built by applying 7 years of HPE OneView and Compute Ops Management domain experience to GenAI.

```
You: What's wrong with srv-db-02 and how do I fix it?
  [agent] wants: get_server_health({"server": "srv-db-02"})
  [tools] result: {"health": "critical", "issue": "Uncorrectable memory error, Processor 1 DIMM 3"}
  [agent] wants: search_docs({"query": "uncorrectable memory error"})
Agent: srv-db-02 has an uncorrectable memory error on Processor 1, DIMM 3. Replace the DIMM before
       powering the server back on (memory_errors.md > Uncorrectable errors) ...
```

## Results

Evaluated on a 22-question set (direct, paraphrased, exact-code, multi-section and out-of-scope questions):

| Retrieval | Hit@4 | MRR | Answers correct | Faithful (no hallucination) | Off-topic refused |
|---|---|---|---|---|---|
| Vector (Gemini embeddings) | 100% | 1.00 | 20/22 (91%) | 22/22 (100%) | 3/3 |
| Hybrid (BM25 + vector, RRF) | 100% | 0.97 | 21/22 (95%) | 22/22 (100%) | 3/3 |
| BM25 only | 68% | 0.68 | n/a | n/a | 3/3 |

On this small corpus, vector search already found every answer, so hybrid did not improve retrieval. Hybrid matters at larger scale and for exact codes and part numbers.

The Databricks version (open-source MiniLM embeddings stored in a Delta table) logs vector, BM25 and hybrid retrieval as separate MLflow runs for side-by-side comparison.

## Architecture

```mermaid
flowchart LR
    U[Client] --> API[FastAPI<br/>guardrails, rate limit, metrics]
    API --> G{LangGraph agent}
    G -->|read tools| T[Fleet API tools<br/>health, firmware]
    G -->|search_docs| R[Hybrid retrieval<br/>BM25 + vector, RRF]
    R --> D[(Runbooks and<br/>FIPS/CNSA docs)]
    G -->|write tool| A[Approval node<br/>interrupt, human decides]
    A --> T
    G --> L[LLM<br/>OpenAI-compatible API]
```

**Agent graph:** `agent → (route) → tools | approval → tools | give_up | END`, with a checkpointer for per-thread memory and pause/resume.

## Use it from any AI assistant (MCP server)

`mcp_server.py` exposes the copilot over the **Model Context Protocol**, so MCP clients such as Claude Desktop, Claude Code or VS Code can use it directly. The client's model does the reasoning; this server provides:

| Type | Name | Notes |
|---|---|---|
| Tools | `list_degraded_servers`, `get_server_health`, `get_latest_firmware`, `search_docs` | Marked read-only |
| Tool | `update_firmware` | Marked destructive; returns a preview unless called with `confirm=true` |
| Resource | `runbook://{name}` | Any runbook in `docs/`, e.g. `runbook://psu_runbook` |
| Prompt | `troubleshoot_server` | A ready-made troubleshooting workflow |

```bash
python test_mcp_client.py            # end-to-end test over stdio, no client app needed
python test_mcp_client.py --search   # also exercises search_docs (needs your .env key)
python mcp_server.py http            # streamable HTTP transport at http://127.0.0.1:8000/mcp
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "infra-ops-copilot": {
      "command": "/absolute/path/to/infra-ops-copilot/.venv/bin/python",
      "args": ["/absolute/path/to/infra-ops-copilot/mcp_server.py"]
    }
  }
}
```

## What's inside

| Layer | Implementation | File |
|---|---|---|
| LLM client | OpenAI-compatible (Gemini / OpenAI / Ollama via `.env`), retries with backoff on 429/5xx, fail-fast timeouts | `llm.py` |
| Structured output | JSON mode + Pydantic schemas with `Literal` enums | `validate.py`, `llm_basics.py` |
| RAG | Heading-aware chunking with overlap and contextual headers, normalized vector index, relevance threshold, citation-enforced prompts with a fixed refusal | `rag.py` |
| Hybrid search | BM25 from scratch + Reciprocal Rank Fusion; gate on cosine OR strong keyword match | `hybrid.py` |
| Evaluation | Hit rate, MRR, refusal accuracy, LLM-as-judge correctness and faithfulness | `evaluate.py`, `eval_set.json` |
| Agent | LangGraph: typed state, conditional routing, step limit, `interrupt()` approval for write actions, checkpointed memory | `agent_graph.py` |
| Lakehouse | Delta table as vector store, Unity Catalog, MLflow tracing and experiment runs | `notebooks/databricks_rag.py` |
| Serving | FastAPI: async approval endpoint, input/output guardrails (injection filter, PII/secret redaction), rate limiting, request IDs, JSON logs, p50/p95 latency, token and cost metrics | `app.py`, `guardrails.py`, `observability.py` |
| MCP server | Tools with read-only/destructive annotations, two-step confirmation for writes, runbook resources, a prompt template; stdio and streamable HTTP | `mcp_server.py`, `test_mcp_client.py` |
| Packaging | Python 3.12 slim, cached dependency layer, non-root user, health check, secrets at runtime | `Dockerfile` |

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add your key and model names
python rag.py ingest            # build the index from docs/
python evaluate.py retrieval    # evaluate retrieval
python agent_graph.py           # chat with the agent in the terminal
uvicorn app:app --reload        # API: open http://127.0.0.1:8000/docs
```

API flow: `POST /chat` → `approval_required` with a `thread_id` → `POST /approve {"thread_id": ..., "approve": true}` → final answer. `GET /metrics` shows latency, tokens and cost.

## Design decisions

- **Approval enforced in code, not prompts.** Write tools route to an interrupt node; the model can request a change but cannot perform one. The approval flag is single-use.
- **No LLM call without relevant context.** Below the relevance threshold, the system refuses without spending tokens or risking a made-up answer.
- **Measure before claiming.** Every retrieval or prompt change is checked against the evaluation set; results are reported even when they did not improve.
- **Provider-agnostic.** Model names and URLs live in configuration. This paid off twice: a retired Gemini model, and Databricks moving models to Unity AI Gateway.

## Lessons learned

- Temperature 0 is not deterministic; quality is measured across many questions, not by exact string matches.
- Embedding scores have a model-specific baseline (about 0.45–0.50 for unrelated text with `gemini-embedding-001`), so thresholds must be tuned per model.
- Databricks' move to Unity AI Gateway broke managed embeddings for Vector Search, so the Databricks version computes embeddings in the notebook and stores them in Delta.
- Pin a well-supported Python version (3.12): newer versions can lack prebuilt wheels for dependencies.

## Next steps

- Postgres checkpointer and Redis rate limiter for multiple API replicas
- Model-based guardrails (e.g. a content-safety classifier, Presidio for PII)
- Larger, harder evaluation set and a bigger document corpus
- Cloud deployment of the container (AWS App Runner / Azure Container Apps)

*The fleet data is mocked; the documents are sample runbooks written for this project, not official vendor documentation.*
