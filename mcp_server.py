"""
Infra Ops Copilot as an MCP (Model Context Protocol) server.

Any MCP client (Claude Desktop, Claude Code, VS Code, the MCP Inspector, your own agent) can connect
and use these capabilities. The CLIENT's LLM does the reasoning; this server only exposes:

    TOOLS      list_degraded_servers, get_server_health, get_latest_firmware, search_docs, update_firmware
    RESOURCES  runbook://<name>          the runbook files in docs/, readable as context
    PROMPTS    troubleshoot_server       a ready-made troubleshooting workflow

Run (stdio transport, how desktop clients launch it):   python mcp_server.py
Run over HTTP (for remote clients):                     python mcp_server.py http
Test without any client app:                            python test_mcp_client.py

stdio rule: stdout carries the protocol messages, so never print() to stdout here; log to stderr.
"""

import logging
import os
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

# Desktop clients may launch this from any folder; the index/ and docs/ paths are relative to the project
os.chdir(Path(__file__).resolve().parent)

import agent_graph as core          # reuse the same mock fleet + hybrid RAG retriever as the LangGraph agent

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("infra-ops-mcp")
DOCS_DIR = Path(__file__).parent / "docs"

mcp = MCPServer(
    name="infra-ops-copilot",
    version="1.0",
    instructions=("Datacenter operations assistant. Use the fleet tools for live server state and "
                  "search_docs for procedures and FIPS/CNSA rules; cite the returned sources. "
                  "update_firmware changes the fleet: show the operator a preview first."),
)

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


# =============================================================== TOOLS
@mcp.tool(annotations=READ_ONLY)
def list_degraded_servers() -> dict:
    """List every server whose health is not ok."""
    log.info("tool list_degraded_servers")
    return core.list_degraded_servers()


@mcp.tool(annotations=READ_ONLY)
def get_server_health(server: str) -> dict:
    """Current health, firmware version and active hardware issue of ONE server, e.g. srv-blade-07."""
    log.info("tool get_server_health %s", server)
    return core.get_server_health(server)


@mcp.tool(annotations=READ_ONLY)
def get_latest_firmware() -> dict:
    """Latest approved firmware baseline version."""
    return core.get_latest_firmware()


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def search_docs(query: str) -> dict:
    """Search the runbooks and FIPS/CNSA security docs (hybrid BM25 + vector search).
    Use for procedures, troubleshooting steps and compliance rules. Returns passages with their source."""
    log.info("tool search_docs %r", query)
    return core.search_docs(query)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True,
                                      openWorldHint=False))
def update_firmware(server: str, version: str, confirm: bool = False) -> dict:
    """Update ONE server's firmware to the approved baseline.
    Call first with confirm=false to get a preview; only call with confirm=true after the operator agrees."""
    current = core.FAKE_FLEET.get(server)
    if current is None:
        return {"error": f"unknown server {server}"}
    if not confirm:                                   # two-step: preview, then explicit confirmation
        return {"status": "preview", "server": server, "from": current["firmware"], "to": version,
                "health": current["health"], "active_issue": current["issue"],
                "next_step": "ask the operator; call again with confirm=true only if they agree"}
    log.info("tool update_firmware %s -> %s (confirmed)", server, version)
    return core.update_firmware(server, version)


# =============================================================== RESOURCES
@mcp.resource("runbook://{name}", mime_type="text/markdown",
              description="A runbook or security document from docs/, e.g. runbook://psu_runbook")
def runbook(name: str) -> str:
    path = DOCS_DIR / f"{name}.md"
    if not path.is_file():
        available = ", ".join(sorted(p.stem for p in DOCS_DIR.glob("*.md")))
        return f"No runbook named '{name}'. Available: {available}"   # helpful text instead of a bare error
    return path.read_text()


# =============================================================== PROMPTS
@mcp.prompt(title="Troubleshoot a server")
def troubleshoot_server(server: str) -> str:
    """Step-by-step troubleshooting of one server using the tools above."""
    return (f"Troubleshoot {server}. 1) Call get_server_health. 2) If there is an active issue, call "
            f"search_docs for the fix and cite the source. 3) Compare its firmware with get_latest_firmware. "
            f"4) Recommend next steps. Do not change anything; if an update is needed, only show a preview.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "http":
        mcp.run(transport="streamable-http")          # serves MCP at http://127.0.0.1:8000/mcp
    else:
        mcp.run()                                     # stdio: the client launches this process
