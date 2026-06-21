# agent/nodes.py
# LangGraph node functions. Each takes AgentState and returns a partial state update.

import json
from datetime import datetime, timezone, timedelta
from rich.console import Console

import config
from agent.state import AgentState
from agent.loop import run_agent_loop
from agent.context import render_existing_sources, compact_search_results
from graph.operations import (
    upsert_source,
    get_all_sources,
    get_new_since,
    mark_source_checked,
    safe_query,
    normalize_url,
)
from prompts.system import (
    PLAN_NODE,
    DISCOVER_SOURCES_NODE,
    FIND_OPPORTUNITIES_NODE,
    EXTRACT_PEOPLE_NODE,
    WRITE_DIGEST_NODE,
    format_profile,
)

console = Console()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _heading(text: str):
    console.rule(f"[bold cyan]{text}[/bold cyan]")


def _info(text: str):
    console.print(f"  [dim]{text}[/dim]")


def _success(text: str):
    console.print(f"  [green]✓[/green] {text}")


def _warn(text: str):
    console.print(f"  [yellow]⚠[/yellow] {text}")


def _extract_json(text: str) -> dict:
    """Try to parse JSON from a model response that may contain surrounding text."""
    # Try direct parse first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    # Look for JSON block in markdown fences
    for fence in ["```json", "```"]:
        if fence in text:
            try:
                start = text.index(fence) + len(fence)
                end = text.index("```", start)
                return json.loads(text[start:end].strip())
            except (ValueError, json.JSONDecodeError):
                pass
    # Look for first { ... } or [ ... ] block
    for open_char, close_char in [('{', '}'), ('[', ']')]:
        try:
            start = text.index(open_char)
            end = text.rindex(close_char) + 1
            return json.loads(text[start:end])
        except (ValueError, json.JSONDecodeError):
            pass
    return None


# ── Node 1: Plan ───────────────────────────────────────────────────────────────

def plan_node(state: AgentState, *, ctx) -> dict:
    """
    Deterministic planning (Phase 1): no LLM call. Seeds config sources (deduped
    via normalize_url) and derives search queries straight from the profile.
    """
    _heading("PLAN")
    if ctx.logger is not None:
        ctx.logger.node_enter("plan")
    profile = state["interest_profile"]

    # Seed the graph with config seed sources on first run. The existence check
    # is keyed on normalize_url so a seed isn't re-added when a normalized
    # variant (trailing slash, http/https, case) already exists.
    existing_keys = {
        normalize_url(r["n"]["url"])
        for r in get_all_sources()
        if r["n"].get("url")
    }

    seeded = 0
    for seed in config.SEED_SOURCES:
        if normalize_url(seed["url"]) not in existing_keys:
            upsert_source(dict(seed))  # copy: upsert mutates the dict (adds id)
            existing_keys.add(normalize_url(seed["url"]))
            seeded += 1

    if seeded:
        _success(f"Seeded {seeded} source(s) from config.")

    # Deterministic query derivation (no LLM, no JSON-parse failure mode),
    # capped by the run's max_queries (resolved from flags/cheap/config).
    location = profile.get("location", "")
    focus_areas = profile["areas"]
    search_queries = [
        f"{area} research opportunities {location}".strip()
        for area in focus_areas
    ][:ctx.budget.max_queries]

    # sources_to_process is INERT in Phase 1 — only the dormant
    # find_opportunities node reads it. Populated for forward-compatibility only.
    all_source_ids = [r["n"]["id"] for r in get_all_sources()]
    sources_to_process = all_source_ids[:config.MAX_SOURCES_PER_RUN]

    _success(f"Plan: {len(search_queries)} query/ies derived; {seeded} seeded.")
    if ctx.logger is not None:
        ctx.logger.node_exit("plan", f"queries={len(search_queries)} seeded={seeded}")

    return {
        "focus_areas": focus_areas,
        "search_queries": search_queries,
        "sources_to_process": sources_to_process,
        "plan_notes": "",
        "discovered_sources": [],
        "discovered_opportunities": [],
        "discovered_people": [],
        "discovered_events": [],
        "errors": [],
    }


# ── Node 2: Discover Sources ───────────────────────────────────────────────────

def discover_sources_node(state: AgentState, *, ctx) -> dict:
    _heading("DISCOVER SOURCES")
    if ctx.logger is not None:
        ctx.logger.node_enter("discover_sources")
    profile = state["interest_profile"]
    queries = state["search_queries"]

    # Pre-snapshot Source ids. "Discovered" is computed as a graph diff (ids
    # present after the loop minus before) — robust to MERGE re-touches and
    # partial failures, and immune to how the model reports tool success.
    before_records = get_all_sources()
    before_ids = {r["n"]["id"] for r in before_records}

    target = getattr(ctx.budget, "target_sources", config.TARGET_SOURCES_PER_RUN)
    user_message = f"""
Interest profile:
{format_profile(profile)}

Suggested starting queries (issue each with search_web on your first turn; add
your own as you learn more):
{json.dumps(queries, indent=2)}

Sources already in the graph (do NOT re-add these):
{render_existing_sources([r["n"] for r in before_records], config.MAX_INJECTED_SOURCE_NAMES)}

Target: aim for roughly {target} strong sources — a guide, not a quota. Stop when
new searches stop surfacing genuinely new, relevant sources; you may exceed the
target while quality stays high.
""".strip()

    _info(f"Running source discovery (target ~{target}, {len(queries)} starting queries)...")
    # Native tool loop: the model drives its own search_web and finishes by
    # emitting a turn with no tool calls. Older search results are compacted to
    # title/url between turns (compact_fn) so context grows slowly. Scraping is
    # not offered here — Tavily snippets are enough to judge source relevance.
    response_text, tool_log = run_agent_loop(
        system_prompt=DISCOVER_SOURCES_NODE,
        user_message=user_message,
        ctx=ctx,
        tool_names=["search_web", "upsert_node"],
        compact_fn=lambda msgs: compact_search_results(
            msgs, keep_recent_turns=config.COMPACT_KEEP_RECENT_TURNS
        ),
    )

    # Graph diff: what actually landed in the graph this run.
    after_records = get_all_sources()
    after_ids = [r["n"]["id"] for r in after_records]
    discovered_ids = set(after_ids) - before_ids
    discovered_sources = [
        r["n"] for r in after_records if r["n"]["id"] in discovered_ids
    ]

    _success(f"Discovered {len(discovered_sources)} new source(s).")
    if ctx.logger is not None:
        for s in discovered_sources:
            ctx.logger.source_upserted(
                s.get("id"), s.get("relevance"), s.get("relevance_rationale", "")
            )
        ctx.logger.node_exit("discover_sources", f"discovered={len(discovered_sources)}")

    # Merge with plan's (inert in Phase 1) sources_to_process queue.
    existing_queue = state.get("sources_to_process", [])
    combined = list(dict.fromkeys(existing_queue + after_ids))

    return {
        "discovered_sources": discovered_sources,
        "sources_to_process": combined[:config.MAX_SOURCES_PER_RUN],
    }


# ── Node 3: Find Opportunities ─────────────────────────────────────────────────

def find_opportunities_node(state: AgentState, *, ctx) -> dict:
    _heading("FIND OPPORTUNITIES")
    profile = state["interest_profile"]
    source_ids = state.get("sources_to_process", [])

    if not source_ids:
        _warn("No sources to process.")
        return {"discovered_opportunities": []}

    # Fetch source details from graph
    sources = []
    for sid in source_ids:
        result = safe_query(f"MATCH (n:Source {{id: '{sid}'}}) RETURN n")
        if result and "n" in result[0]:
            sources.append(result[0]["n"])

    _info(f"Processing {len(sources)} source(s) for opportunities...")

    user_message = f"""
Interest profile:
{format_profile(profile)}

Sources to process (scrape each and extract opportunities):
{json.dumps(sources, indent=2)}

For each source:
1. Scrape the URL.
2. Extract ALL relevant opportunities (be inclusive — roles, projects, PhD positions,
   internships, scholarships, volunteer research, open-source contributions).
3. Upsert each as an Opportunity node.
4. Create a HOSTED_BY edge from each Opportunity to its Source.

If a source page links to sub-pages with specific opportunity details, scrape those too.
After processing each source, call mark it as checked by upserting it with last_checked set.

Focus particularly on anything related to: {', '.join(profile['areas'])}.
Location preference: {profile['location']} but include remote opportunities.

When you have finished processing all sources, provide a summary of what you found.
""".strip()

    response_text, tool_log = run_agent_loop(
        system_prompt=FIND_OPPORTUNITIES_NODE,
        user_message=user_message,
        ctx=ctx,
        tool_names=["scrape_page", "search_web", "upsert_node", "upsert_edge", "query_graph"],
        max_iterations=config.MAX_SOURCES_PER_RUN * 6,
    )

    # Collect upserted opportunities
    new_opportunities = []
    for t in tool_log:
        if t["name"] == "upsert_node" and t["inputs"].get("node_type") == "Opportunity":
            result = _extract_json(t["result"]) or {}
            if result.get("success"):
                props = t["inputs"].get("properties", {})
                props["id"] = result.get("id")
                new_opportunities.append(props)

    # Mark sources as checked
    for sid in source_ids:
        mark_source_checked(sid)

    _success(f"Found {len(new_opportunities)} opportunity/ies.")

    return {"discovered_opportunities": new_opportunities}


# ── Node 4: Extract People ─────────────────────────────────────────────────────

def extract_people_node(state: AgentState, *, ctx) -> dict:
    _heading("EXTRACT PEOPLE")
    profile = state["interest_profile"]
    opportunities = state.get("discovered_opportunities", [])
    sources = state.get("discovered_sources", [])

    if not opportunities and not sources:
        _warn("No opportunities or sources to extract people from.")
        return {"discovered_people": []}

    user_message = f"""
Interest profile:
{format_profile(profile)}

Opportunities discovered this run:
{json.dumps(opportunities[:20], indent=2)}

New sources discovered this run:
{json.dumps(sources[:10], indent=2)}

Tasks:
1. For each opportunity above, if it has a URL, scrape it and extract any named
   people (supervisors, researchers, contacts, team members). Upsert each as a
   Person node and create AFFILIATED_WITH or SUPERVISES edges.

2. Run targeted searches to find researchers and academics working in these areas:
   - "{profile['areas'][0]} researcher {profile['location']}"
   - "{profile['areas'][1] if len(profile['areas']) > 1 else profile['areas'][0]} professor Australia"
   - "AI safety researcher Melbourne"
   Upsert any relevant people you find.

3. For any labs or research groups in the sources list, search for their members
   and upsert them.

Only record verifiable information. Do not invent emails or roles.
""".strip()

    response_text, tool_log = run_agent_loop(
        system_prompt=EXTRACT_PEOPLE_NODE,
        user_message=user_message,
        ctx=ctx,
        tool_names=["search_web", "scrape_page", "upsert_node", "upsert_edge", "query_graph"],
        max_iterations=config.MAX_SEARCH_CALLS_PER_NODE * 2,
    )

    new_people = []
    for t in tool_log:
        if t["name"] == "upsert_node" and t["inputs"].get("node_type") == "Person":
            result = _extract_json(t["result"]) or {}
            if result.get("success"):
                props = t["inputs"].get("properties", {})
                props["id"] = result.get("id")
                new_people.append(props)

    _success(f"Found {len(new_people)} person/people.")

    return {"discovered_people": new_people}


# ── Node 5: Write Digest ───────────────────────────────────────────────────────

def write_digest_node(state: AgentState, *, ctx) -> dict:
    _heading("WRITE DIGEST")

    run_start = state.get("run_start", datetime.now(timezone.utc).isoformat())
    # Look back 25h to catch anything that may have been timestamped slightly before run
    lookback = (
        datetime.fromisoformat(run_start) - timedelta(hours=25)
    ).isoformat()

    user_message = f"""
Run started at: {run_start}
Look back to: {lookback}

Please query the graph for:
1. All Opportunity nodes with discovered_at > '{lookback}'
2. All Source nodes with discovered_at > '{lookback}'
3. All Person nodes with discovered_at > '{lookback}'
4. All Event nodes with discovered_at > '{lookback}'
5. Total counts of all node types (for graph_stats)

Also note:
- This run discovered {len(state.get('discovered_opportunities', []))} opportunities
- This run discovered {len(state.get('discovered_sources', []))} sources
- This run discovered {len(state.get('discovered_people', []))} people

Interest profile summary: {format_profile(state['interest_profile'])}

For each new opportunity, add a 'why_relevant' field explaining in one sentence
why it matches the interest profile.

Output valid JSON matching the digest schema.
""".strip()

    response_text, tool_log = run_agent_loop(
        system_prompt=WRITE_DIGEST_NODE,
        user_message=user_message,
        ctx=ctx,
        tool_names=["query_graph"],
        max_iterations=10,
    )

    digest = _extract_json(response_text) or {
        "run_date": run_start,
        "summary": "Digest generation failed — see raw output.",
        "raw": response_text,
        "new_opportunities": state.get("discovered_opportunities", []),
        "new_sources": state.get("discovered_sources", []),
        "new_people": state.get("discovered_people", []),
        "new_events": state.get("discovered_events", []),
        "graph_stats": {},
    }

    _success("Digest written.")
    return {"digest": digest, "digest_text": response_text}
