"""
Test the MCP server end to end, the way a real client (Claude Desktop, an IDE) talks to it:
start it as a subprocess, speak MCP over stdio, list its capabilities and call each one.

Run:  python test_mcp_client.py
      python test_mcp_client.py --search      also run search_docs (needs your .env API key)
"""

import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# same Python (your venv) and same environment, so the server sees the installed packages
SERVER = StdioServerParameters(command=sys.executable, args=["mcp_server.py"], env=dict(os.environ))


def show(title: str, result) -> None:
    text = " ".join(getattr(c, "text", "") for c in getattr(result, "content", []) or getattr(result, "contents", []))
    print(f"\n== {title}\n{text[:400]}")


async def main(run_search: bool) -> None:
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            info = await session.initialize()                     # 1. handshake
            print(f"Connected to: {info.server_info.name} {info.server_info.version}")

            tools = await session.list_tools()                     # 2. discovery
            print("\nTools:")
            for t in tools.tools:
                hints = t.annotations
                flag = "destructive" if hints and hints.destructive_hint else "read-only"
                print(f"  - {t.name:22} [{flag}] {t.description.splitlines()[0]}")
            templates = await session.list_resource_templates()
            print("Resource templates:", [r.uri_template for r in templates.resource_templates])
            prompts = await session.list_prompts()
            print("Prompts:", [p.name for p in prompts.prompts])

            # 3. calls
            show("list_degraded_servers", await session.call_tool("list_degraded_servers", {}))
            show("get_server_health srv-db-02", await session.call_tool("get_server_health", {"server": "srv-db-02"}))
            show("update_firmware (no confirm -> preview only)",
                 await session.call_tool("update_firmware", {"server": "srv-blade-07", "version": "2.95"}))
            show("get_server_health srv-blade-07 (firmware must be unchanged)",
                 await session.call_tool("get_server_health", {"server": "srv-blade-07"}))
            show("unknown server", await session.call_tool("get_server_health", {"server": "srv-xyz"}))
            show("resource runbook://psu_runbook", await session.read_resource("runbook://psu_runbook"))
            prompt = await session.get_prompt("troubleshoot_server", {"server": "srv-db-02"})
            print("\n== prompt troubleshoot_server\n", prompt.messages[0].content.text[:200])
            if run_search:
                show("search_docs 'Is AES-128 allowed under CNSA?'",
                     await session.call_tool("search_docs", {"query": "Is AES-128 allowed under CNSA?"}))
    print("\nAll MCP calls completed.")


if __name__ == "__main__":
    asyncio.run(main("--search" in sys.argv))
