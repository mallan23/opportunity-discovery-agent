# agent/tools.py
# Tool definitions in Anthropic's format, plus executor functions.
# Each tool is defined twice: as a schema dict for the API, and as a Python fn.

import json
from tavily import TavilyClient
from firecrawl import FirecrawlApp
import config
from graph.operations import (
    upsert_node as _upsert_node,
    upsert_edge as _upsert_edge,
    safe_query as _safe_query,
    get_all_sources,
)

# ── Clients (lazy init) ────────────────────────────────────────────────────────

_tavily = None
_firecrawl = None


def get_tavily():
    global _tavily
    if _tavily is None:
        _tavily = TavilyClient(api_key=config.TAVILY_API_KEY)
    return _tavily


def get_firecrawl():
    global _firecrawl
    if _firecrawl is None:
        _firecrawl = FirecrawlApp(api_key=config.FIRECRAWL_API_KEY)
    return _firecrawl


# ── Tool executor functions ────────────────────────────────────────────────────

def search_web(query: str, max_results: int = 5) -> str:
    """Search the web via Tavily. Returns JSON list of {title, url, content}."""
    try:
        results = get_tavily().search(
            query=query,
            max_results=min(max_results, 8),
            search_depth="basic",
        )
        items = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", "")[:600],  # truncate snippets
            }
            for r in results.get("results", [])
        ]
        return json.dumps(items)
    except Exception as e:
        return json.dumps({"error": str(e)})


def scrape_page(url: str) -> str:
    """
    Scrape a single URL with Firecrawl. Returns cleaned markdown content.
    Truncated to ~4000 chars to keep context manageable.
    """
    try:
        # Firecrawl v2 SDK: scrape(...) returns a Document object (not a dict).
        doc = get_firecrawl().scrape(
            url,
            formats=["markdown"],
            only_main_content=True,
        )
        content = getattr(doc, "markdown", None) or ""
        if not content:
            return json.dumps({"error": "No content returned", "url": url})
        # Truncate long pages — agent can request sub-pages if needed
        return json.dumps({"url": url, "content": content[:4000]})
    except Exception as e:
        return json.dumps({"error": str(e), "url": url})


def upsert_node(node_type: str, properties: dict) -> str:
    """
    Add or update a node in the knowledge graph.
    node_type: Source | Opportunity | Person | Event
    Returns the assigned node id.
    """
    try:
        node_id = _upsert_node(node_type, properties)
        return json.dumps({"success": True, "id": node_id, "node_type": node_type})
    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})


def upsert_edge(from_id: str, edge_type: str, to_id: str) -> str:
    """
    Create a relationship between two graph nodes.
    Valid edge types: HOSTED_BY, AFFILIATED_WITH, POSTED, SUPERVISES,
    SPEAKING_AT, RELATED_TO
    """
    try:
        ok = _upsert_edge(from_id, edge_type, to_id)
        return json.dumps({"success": ok, "edge": f"({from_id})-[{edge_type}]->({to_id})"})
    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})


def query_graph(cypher: str) -> str:
    """
    Run a read-only Cypher query against the knowledge graph.
    Example: MATCH (n:Source) RETURN n.name, n.url LIMIT 20
    Write operations (CREATE, MERGE, SET, DELETE) are blocked.
    """
    try:
        results = _safe_query(cypher)
        return json.dumps(results[:50])  # cap response size
    except Exception as e:
        return json.dumps({"error": str(e)})


def list_sources() -> str:
    """Return all Source nodes currently in the graph."""
    try:
        sources = get_all_sources()
        simplified = [
            {"id": r["n"]["id"], "name": r["n"]["name"], "url": r["n"]["url"]}
            for r in sources
        ]
        return json.dumps(simplified)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ── Tool executor dispatch ─────────────────────────────────────────────────────

TOOL_EXECUTOR = {
    "search_web": lambda inp: search_web(inp["query"], inp.get("max_results", 5)),
    "scrape_page": lambda inp: scrape_page(inp["url"]),
    "upsert_node": lambda inp: upsert_node(inp["node_type"], inp["properties"]),
    "upsert_edge": lambda inp: upsert_edge(inp["from_id"], inp["edge_type"], inp["to_id"]),
    "query_graph": lambda inp: query_graph(inp["cypher"]),
    "list_sources": lambda inp: list_sources(),
}


def execute_tool(name: str, inputs: dict) -> str:
    if name not in TOOL_EXECUTOR:
        return json.dumps({"error": f"Unknown tool: {name}"})
    return TOOL_EXECUTOR[name](inputs)


# ── Per-run, budget-aware tool executor ────────────────────────────────────────

# Returned to the model (as a tool_result) when a budget cap is hit. Phrased so
# the model wraps up cleanly rather than treating it as an error to retry.
def _budget_sentinel(message: str) -> str:
    return json.dumps({"budget_exhausted": True, "message": message})


def make_tool_executor(ctx):
    """
    Build a tool executor bound to a RunContext.

    External-call tools (search_web/scrape_page) and Source upserts are gated on
    ctx.budget BEFORE the costly call; when a cap is hit the tool returns the
    budget-exhausted sentinel instead of calling out. search_web/scrape_page are
    routed through ctx.search_fn/ctx.scrape_fn so --dry-run can swap in stubs.
    """
    budget = ctx.budget

    def execute(name: str, inputs: dict) -> str:
        if name == "search_web":
            if not budget.can_search():
                return _budget_sentinel(
                    "Search budget reached. Stop searching and summarise your findings."
                )
            budget.searches_used += 1
            requested = inputs.get("max_results", budget.max_results)
            max_results = min(requested, budget.max_results)
            return ctx.search_fn(inputs["query"], max_results)

        if name == "scrape_page":
            if not budget.can_scrape():
                return _budget_sentinel(
                    "Scrape budget reached. Stop scraping and summarise your findings."
                )
            budget.scrapes_used += 1
            return ctx.scrape_fn(inputs["url"])

        if name == "upsert_node":
            if inputs.get("node_type") == "Source" and not budget.can_upsert_source():
                return _budget_sentinel(
                    "Source limit reached. Stop adding sources and summarise your findings."
                )
            result = upsert_node(inputs["node_type"], inputs["properties"])
            if inputs.get("node_type") == "Source" and (_succeeded(result)):
                budget.sources_upserted += 1
            return result

        if name == "upsert_edge":
            return upsert_edge(inputs["from_id"], inputs["edge_type"], inputs["to_id"])

        if name == "query_graph":
            return query_graph(inputs["cypher"])

        if name == "list_sources":
            return list_sources()

        return json.dumps({"error": f"Unknown tool: {name}"})

    return execute


def _succeeded(result: str) -> bool:
    """True if a tool wrapper's JSON result reports success."""
    try:
        return bool(json.loads(result).get("success"))
    except (json.JSONDecodeError, AttributeError):
        return False


# ── Tool schemas for Anthropic API ────────────────────────────────────────────

ALL_TOOLS = [
    {
        "name": "search_web",
        "description": (
            "Search the web using Tavily. Use this to discover sources, find people, "
            "or look up opportunities. Returns a list of results with title, url, and snippet."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 5, max 8)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "scrape_page",
        "description": (
            "Scrape the full content of a URL. Use after search to get full page details. "
            "Returns cleaned markdown. Prefer this over search for known URLs."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL to scrape"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "upsert_node",
        "description": (
            "Add or update a node in the knowledge graph. "
            "node_type must be: Source, Opportunity, Person, or Event. "
            "Call this for every new entity you discover."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "node_type": {
                    "type": "string",
                    "enum": ["Source", "Opportunity", "Person", "Event"],
                },
                "properties": {
                    "type": "object",
                    "description": (
                        "Node properties. For Source: name, url, type (university|company|lab|job_board|org|community), "
                        "and ALWAYS include relevance (float 0-1 scoring how relevant the source is to the interest profile), "
                        "relevance_rationale (one short sentence justifying the score), and recurrence (set to \"asserted\"). "
                        "For Opportunity: title, url, type (role|project|grant|internship|phd|honours|masters|scholarship|volunteer|other), "
                        "description, deadline, location. "
                        "For Person: name, role, affiliation, profile_url, email. "
                        "For Event: name, type (conference|seminar|meetup|workshop|talk|hackathon), url, date, location."
                    ),
                },
            },
            "required": ["node_type", "properties"],
        },
    },
    {
        "name": "upsert_edge",
        "description": (
            "Create a relationship between two existing graph nodes using their ids. "
            "Valid edges: Opportunity-HOSTED_BY->Source, Person-AFFILIATED_WITH->Source, "
            "Person-SUPERVISES->Opportunity, Person-POSTED->Opportunity, "
            "Event-HOSTED_BY->Source, Person-SPEAKING_AT->Event, "
            "Opportunity-RELATED_TO->Opportunity, Person-RELATED_TO->Person, "
            "Event-RELATED_TO->Opportunity."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "from_id": {"type": "string", "description": "ID of the source node"},
                "edge_type": {
                    "type": "string",
                    "enum": [
                        "HOSTED_BY", "AFFILIATED_WITH", "POSTED", "SUPERVISES",
                        "SPEAKING_AT", "RELATED_TO",
                    ],
                },
                "to_id": {"type": "string", "description": "ID of the target node"},
            },
            "required": ["from_id", "edge_type", "to_id"],
        },
    },
    {
        "name": "query_graph",
        "description": (
            "Run a read-only Cypher query on the knowledge graph. "
            "Use this to check what already exists before upserting. "
            "Example: MATCH (n:Source) RETURN n.name, n.id, n.url LIMIT 20"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "cypher": {"type": "string", "description": "Read-only Cypher query"},
            },
            "required": ["cypher"],
        },
    },
    {
        "name": "list_sources",
        "description": "Return all Source nodes currently in the knowledge graph (id, name, url).",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]


def get_tools(names: list[str] = None) -> list[dict]:
    """Return tool schemas, optionally filtered to a subset by name."""
    if names is None:
        return ALL_TOOLS
    return [t for t in ALL_TOOLS if t["name"] in names]
