# agent/graph.py
# Assembles the LangGraph StateGraph from node functions.

import functools

from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes import (
    plan_node,
    discover_sources_node,
    # Dormant nodes — imported to keep the module valid, NOT wired in Phase 1:
    find_opportunities_node,  # reactivated in Phase 2
    extract_people_node,      # reactivated in Phase 3
    write_digest_node,        # reactivated in Phase 4
)


def build_graph(ctx):
    """
    Build and compile the Phase 1 agent graph, binding the per-run RunContext
    into each node.

    Flow (Phase 1):
        plan → discover_sources → END

    Dormant (defined in agent/nodes.py, intentionally NOT wired in Phase 1):
        find_opportunities  → Phase 2
        extract_people      → Phase 3
        write_digest        → Phase 4

    `ctx` (client + tool callables + budget + logger) lives outside the merged
    AgentState; it is bound into each node via functools.partial so nodes stay
    pure (state) -> dict from LangGraph's perspective.
    """
    g = StateGraph(AgentState)

    g.add_node("plan", functools.partial(plan_node, ctx=ctx))
    g.add_node("discover_sources", functools.partial(discover_sources_node, ctx=ctx))

    g.set_entry_point("plan")
    g.add_edge("plan", "discover_sources")
    g.add_edge("discover_sources", END)

    return g.compile()
