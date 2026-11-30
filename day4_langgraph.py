"""
Day 4 — The Infra Ops agent rebuilt as a LangGraph state machine.

    START ─► agent ──(route)──► tools ─────────► agent  (loop)
                     ├──────► approval ─► tools ─► agent   (write action: a human must approve)
                     ├──────► give_up ─► END               (step limit reached)
                     └──────► END                          (final answer)

What LangGraph adds over the Day 2 while-loop:
  * explicit, typed STATE shared by every node
  * NODES (functions) + EDGES (who runs next), incl. CONDITIONAL routing
  * a CHECKPOINTER: memory per conversation thread, and the ability to PAUSE (interrupt) and RESUME
  * the graph can be drawn, inspected and tested node by node

Install once:   pip install langgraph
Run:            python day4_langgraph.py          (chat)
                python day4_langgraph.py graph    (print the graph as Mermaid; paste into mermaid.live)
Needs in this folder: llm.py, day2_rag.py, hybrid.py, docs/ + index/ (python day2_rag.py ingest), .env
"""

import json
import operator
import sys
import uuid
from typing import Annotated, Optional, TypedDict

from day2_rag import MIN_SCORE, TOP_K, load_index
from hybrid import Retriever
from llm import chat

# =============================================================== TOOLS (same mock fleet as Day 2)
FAKE_FLEET = {
    "srv-blade-07": {"health": "degraded", "firmware": "2.81", "issue": "Power Supply 2 failed, redundancy lost"},
    "srv-blade-12": {"health": "ok", "firmware": "2.95", "issue": None},
    "srv-db-02": {"health": "critical", "firmware": "2.95", "issue": "Uncorrectable memory error, Processor 1 DIMM 3"},
    "srv-stor-01": {"health": "degraded", "firmware": "2.90", "issue": "Logical drive 1 degraded, RAID 5, 1 drive failed"},
}
LATEST_FIRMWARE = "2.95"
RETRIEVER = Retriever(*load_index())                  # Day 3 hybrid search over the Day 2 index


def get_server_health(server: str) -> dict:
    return FAKE_FLEET.get(server, {"error": f"unknown server {server}"})


def list_degraded_servers() -> dict:
    return {"servers": [n for n, s in FAKE_FLEET.items() if s["health"] != "ok"]}


def get_latest_firmware() -> dict:
    return {"latest": LATEST_FIRMWARE}


def search_docs(query: str) -> dict:
    hits = RETRIEVER.search(query, mode="hybrid", k=TOP_K, min_score=MIN_SCORE)
    if not hits:
        return {"results": [], "note": "no relevant documentation found"}
    return {"results": [{"source": f"{h['source']} > {h['section']}", "text": h["text"]} for h in hits]}


def update_firmware(server: str, version: str) -> dict:
    """WRITE action. Only ever called after the approval node recorded a human 'yes'."""
    if server not in FAKE_FLEET:
        return {"error": f"unknown server {server}"}
    if version != LATEST_FIRMWARE:
        return {"error": f"version {version} is not the approved baseline ({LATEST_FIRMWARE})"}
    FAKE_FLEET[server]["firmware"] = version
    return {"status": "success", "server": server, "firmware": version}


TOOL_IMPLS = {f.__name__: f for f in
              (get_server_health, list_degraded_servers, get_latest_firmware, search_docs, update_firmware)}
WRITE_TOOLS = {"update_firmware"}                     # anything that changes the fleet needs approval


def _tool(name, description, params=None, required=None):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": params or {}, "required": required or []}}}


TOOLS = [
    _tool("get_server_health", "Current health, firmware version and active issue of ONE server.",
          {"server": {"type": "string"}}, ["server"]),
    _tool("list_degraded_servers", "List every server whose health is not ok."),
    _tool("get_latest_firmware", "Latest approved firmware version."),
    _tool("search_docs", "Search runbooks and security docs: procedures, troubleshooting, FIPS/CNSA rules.",
          {"query": {"type": "string", "description": "a focused search query"}}, ["query"]),
    _tool("update_firmware", "Update ONE server's firmware to the approved baseline. Requires operator approval.",
          {"server": {"type": "string"}, "version": {"type": "string"}}, ["server", "version"]),
]

SYSTEM = """You are an infrastructure operations assistant.
- Use fleet tools for server status and firmware; never guess fleet data.
- Use search_docs for procedures and security/compliance rules; answer only from what it returns and cite
  the source like (psu_runbook.md > Replacement procedure). At most 2 searches per question.
- Before update_firmware, check the server's health. If it has an active hardware issue, warn the operator
  in your reply that the issue should be fixed first.
- If a tool result says an action was cancelled, accept it and do not retry."""

MAX_TOOL_ROUNDS = 6


# =============================================================== STATE
class AgentState(TypedDict):
    # `operator.add` is the REDUCER: a node returns NEW messages and LangGraph appends them to the list
    messages: Annotated[list[dict], operator.add]
    # no reducer = last value wins. Set by the approval node, read (and cleared) by the tools node.
    approved: Optional[bool]


# =============================================================== HELPERS (pure functions: easy to test)
def last_assistant(state: AgentState) -> dict:
    return next(m for m in reversed(state["messages"]) if m["role"] == "assistant")


def tool_rounds_this_turn(messages: list[dict]) -> int:
    """How many tool rounds since the user's latest message (the step limit is per question)."""
    count = 0
    for m in reversed(messages):
        if m["role"] == "user":
            break
        if m["role"] == "assistant" and m.get("tool_calls"):
            count += 1
    return count


def route_after_agent(state: AgentState) -> str:
    """CONDITIONAL EDGE: decide which node runs after the agent."""
    msg = last_assistant(state)
    calls = msg.get("tool_calls") or []
    if not calls:
        return "end"
    if tool_rounds_this_turn(state["messages"]) > MAX_TOOL_ROUNDS:
        return "give_up"
    if any(c["function"]["name"] in WRITE_TOOLS for c in calls):
        return "approval"
    return "tools"


# =============================================================== NODES
def agent_node(state: AgentState) -> dict:
    """Ask the LLM what to do next. Returns ONE new assistant message (appended by the reducer)."""
    resp = chat([{"role": "system", "content": SYSTEM}] + state["messages"], tools=TOOLS)
    msg = resp.choices[0].message.model_dump(exclude_none=True)   # SDK object -> plain dict (storable)
    msg.setdefault("content", "")
    return {"messages": [msg]}


def approval_node(state: AgentState) -> dict:
    """Human-in-the-loop: PAUSE the graph here until a person answers. The LLM cannot skip this node."""
    from langgraph.types import interrupt
    calls = [c for c in last_assistant(state)["tool_calls"] if c["function"]["name"] in WRITE_TOOLS]
    request = []
    for c in calls:
        args = json.loads(c["function"]["arguments"] or "{}")
        request.append({"action": c["function"]["name"], "args": args,
                        "current": FAKE_FLEET.get(args.get("server"), {})})
    answer = interrupt({"approve": request})          # graph stops; resumes with Command(resume=<answer>)
    return {"approved": str(answer).strip().lower() in ("y", "yes")}


def tools_node(state: AgentState) -> dict:
    """Run every tool the agent asked for. Write tools run only if approved."""
    out = []
    for c in last_assistant(state)["tool_calls"]:
        name = c["function"]["name"]
        args = json.loads(c["function"]["arguments"] or "{}")
        if name in WRITE_TOOLS and not state.get("approved"):
            result = {"status": "cancelled", "reason": "operator declined"}
        elif name in TOOL_IMPLS:
            result = TOOL_IMPLS[name](**args)
        else:
            result = {"error": f"unknown tool {name}"}
        out.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)})
    return {"messages": out, "approved": None}        # clear approval so it is never reused


def give_up_node(state: AgentState) -> dict:
    return {"messages": [{"role": "assistant",
                          "content": "I stopped after too many steps. Please ask a narrower question."}]}


# =============================================================== GRAPH
def build_graph():
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_node("approval", approval_node)
    g.add_node("give_up", give_up_node)

    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent,
                            {"tools": "tools", "approval": "approval", "give_up": "give_up", "end": END})
    g.add_edge("approval", "tools")
    g.add_edge("tools", "agent")
    g.add_edge("give_up", END)
    # MemorySaver keeps every thread's state in RAM: conversation memory + the ability to resume an interrupt
    return g.compile(checkpointer=MemorySaver())


# =============================================================== CLI
def show_updates(stream) -> None:
    """Print which node ran and what it did: a live trace of the graph."""
    for update in stream:
        for node, data in update.items():
            if node == "__interrupt__":
                continue
            for m in (data or {}).get("messages", []):
                if m["role"] == "assistant" and m.get("tool_calls"):
                    calls = ", ".join(f"{c['function']['name']}({c['function']['arguments']})" for c in m["tool_calls"])
                    print(f"  [{node}] wants: {calls}")
                elif m["role"] == "tool":
                    print(f"  [{node}] result: {m['content'][:110]}")


def pending_interrupt(graph, config):
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        for intr in getattr(task, "interrupts", ()):
            return intr.value
    return None


def main():
    from langgraph.types import Command
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}    # one thread = one conversation
    print(f"LangGraph agent ready | servers: {', '.join(FAKE_FLEET)} | 'new' = new thread, 'q' = quit")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("q", "quit", "exit"):
            break
        if not q:
            continue
        if q.lower() == "new":
            config = {"configurable": {"thread_id": str(uuid.uuid4())}}
            print("  new thread (fresh memory)")
            continue
        try:
            show_updates(graph.stream({"messages": [{"role": "user", "content": q}]}, config, stream_mode="updates"))
            while (req := pending_interrupt(graph, config)) is not None:          # paused for approval
                for item in req["approve"]:
                    cur = item["current"]
                    print(f"\n  APPROVAL NEEDED: {item['action']} {item['args']}"
                          f"\n  current: health={cur.get('health')} firmware={cur.get('firmware')} issue={cur.get('issue')}")
                answer = input("  Approve? (yes/no): ")
                show_updates(graph.stream(Command(resume=answer), config, stream_mode="updates"))
            final = graph.get_state(config).values["messages"][-1]
            print(f"\nAgent: {final.get('content')}")
        except Exception as e:
            print(f"  [error] {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "graph":
        print(build_graph().get_graph().draw_mermaid())
    else:
        main()
