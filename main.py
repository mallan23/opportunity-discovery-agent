#!/usr/bin/env python3
# main.py — CLI entry point for the research agent.

import json
import sys
from datetime import datetime, timezone

import click
from rich.console import Console

import config
from graph.db import verify_connection, initialise_schema
from graph.operations import safe_query, get_all_sources, get_new_since
from agent.graph import build_graph
from agent.runtime import RunBudget, build_run_context
from agent.run_logger import RunLogger
from digest.reporter import print_sources_summary
import os
if os.getenv("LANGCHAIN_TRACING_V2"):
    from langsmith import Client  # ensures SDK is initialised

console = Console()


def build_initial_state(run_id: str) -> dict:
    """Construct the initial AgentState for a fresh run."""
    return {
        "interest_profile": config.INTEREST_PROFILE,
        "run_id": run_id,
        "run_start": run_id,
        "focus_areas": [],
        "search_queries": [],
        "sources_to_process": [],
        "plan_notes": "",
        "discovered_sources": [],
        "discovered_opportunities": [],
        "discovered_people": [],
        "discovered_events": [],
        "digest": {},
        "digest_text": "",
        "errors": [],
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

@click.group()
def cli():
    """Research Agent — builds and expands your AI research opportunity graph."""
    pass


@cli.command()
def init_db():
    """
    Initialise the Neo4j schema (constraints + indexes).
    Run this once before your first `run`.
    """
    console.print("[bold]Initialising database schema...[/bold]")
    if not verify_connection():
        console.print("[red]✗ Cannot connect to Neo4j. Check NEO4J_URI and credentials in .env[/red]")
        sys.exit(1)
    initialise_schema()
    console.print("[green]✓ Database ready.[/green]")


def resolve_caps(*, cheap, no_scrape, max_queries, max_searches,
                 max_results, max_sources, max_tokens, target_sources=None) -> dict:
    """
    Resolve the per-run caps. Precedence: explicit flags > --cheap preset >
    config defaults. `--no-scrape` (or the cheap preset) forces max_scrapes = 0.
    """
    caps = {
        "max_queries": config.MAX_QUERIES,
        "max_searches": config.MAX_SEARCH_CALLS_PER_NODE,
        "max_results": config.MAX_RESULTS_PER_SEARCH,
        "max_sources": config.MAX_SOURCES_PER_RUN,
        "target_sources": config.TARGET_SOURCES_PER_RUN,
        "max_tokens": config.MAX_TOKENS_PER_RUN,
        "max_scrapes": config.MAX_SCRAPES_PER_RUN,
        "no_scrape": False,
    }
    if cheap:
        caps.update(config.CHEAP_PRESET)

    overrides = {
        "max_queries": max_queries,
        "max_searches": max_searches,
        "max_results": max_results,
        "max_sources": max_sources,
        "target_sources": target_sources,
        "max_tokens": max_tokens,
    }
    for key, value in overrides.items():
        if value is not None:
            caps[key] = value

    if no_scrape:
        caps["no_scrape"] = True
    if caps["no_scrape"]:
        caps["max_scrapes"] = 0
    return caps


@cli.command()
@click.option("--cheap", is_flag=True, help="Tightly capped real run for cost smoke-testing.")
@click.option("--dry-run", is_flag=True, help="Stub the LLM + Tavily + Firecrawl: zero external calls / tokens.")
@click.option("--no-scrape", is_flag=True, help="Disable confirmatory scraping (max scrapes = 0).")
@click.option("--max-queries", type=int, default=None, help="Override queries derived from the profile.")
@click.option("--max-searches", type=int, default=None, help="Override max Tavily searches.")
@click.option("--max-results", type=int, default=None, help="Override results per search.")
@click.option("--max-sources", type=int, default=None, help="Override the HARD ceiling on Source upserts per run.")
@click.option("--target-sources", type=int, default=None, help="Override the SOFT target the model aims for (a guide, not a hard cap).")
@click.option("--max-tokens", type=int, default=None, help="Override the cumulative token hard stop.")
@click.option("--debug-tokens", is_flag=True, help="Dump full per-call request/response payloads to logs/run_<id>.tokens.jsonl.")
def run(cheap, dry_run, no_scrape, max_queries, max_searches, max_results, max_sources, target_sources, max_tokens, debug_tokens):
    """
    Run the Phase 1 pipeline: plan -> discover_sources.

    Caps are resolved as: explicit flags > --cheap preset > config defaults.
    --dry-run stubs all paid services (zero tokens) but still uses the local graph.
    """
    if not verify_connection():
        console.print("[red]✗ Cannot connect to Neo4j. Run `python main.py init-db` first.[/red]")
        sys.exit(1)

    caps = resolve_caps(
        cheap=cheap, no_scrape=no_scrape, max_queries=max_queries,
        max_searches=max_searches, max_results=max_results,
        max_sources=max_sources, target_sources=target_sources, max_tokens=max_tokens,
    )
    mode = "DRY-RUN" if dry_run else ("CHEAP" if cheap else "FULL")

    run_id = datetime.now(timezone.utc).isoformat()
    console.print(f"\n[bold cyan]Discovery Agent Run[/bold cyan]  [dim]{run_id}[/dim]")
    console.print(f"[dim]mode={mode}  model={config.MODEL}  caps={caps}[/dim]\n")

    budget = RunBudget(
        max_searches=caps["max_searches"],
        max_scrapes=caps["max_scrapes"],
        max_sources=caps["max_sources"],
        max_iterations=config.MAX_TOOL_LOOP_ITERATIONS,
        max_tokens=caps["max_tokens"],
        max_queries=caps["max_queries"],
        max_results=caps["max_results"],
        target_sources=caps["target_sources"],
    )
    logger = RunLogger(run_id, console=console, debug_payloads=debug_tokens)
    logger.run_config({"mode": mode, "model": config.MODEL, "debug_tokens": debug_tokens, **caps})

    ctx = build_run_context(budget, dry_run=dry_run, logger=logger)
    graph = build_graph(ctx)
    initial_state = build_initial_state(run_id)

    # Snapshot the graph before the run so a crash can still report what persisted
    # (upserts commit immediately + idempotently, so a failed run loses nothing).
    try:
        before_ids = {r["n"]["id"] for r in get_all_sources()}
    except Exception:
        before_ids = set()

    try:
        final_state = graph.invoke(initial_state)
    except Exception as e:
        logger.error("Agent run failed", exc=e)
        # Flush diagnostics so a crashed run still leaves usable artefacts: the
        # token summary, plus how many sources were upserted before the crash.
        logger.budget_state(budget)
        logger.tokens_summary(budget)
        try:
            discovered = {r["n"]["id"] for r in get_all_sources()} - before_ids
            logger.event(
                f"DISCOVERED-SO-FAR  {len(discovered)} new source(s) persisted before the crash"
            )
        except Exception:
            pass
        console.print(f"[red]Agent run failed: {e}[/red]")
        console.print(f"[dim]log: {logger.path}[/dim]")
        logger.close()
        raise

    errors = final_state.get("errors", [])
    if errors:
        console.print(f"\n[yellow]Errors during run ({len(errors)}):[/yellow]")
        for err in errors:
            console.print(f"  [dim]{err}[/dim]")

    # Terminal summary: discovered count (graph diff) + all sources by relevance.
    discovered = final_state.get("discovered_sources", [])
    all_sources = [r["n"] for r in get_all_sources()]
    print_sources_summary(all_sources, discovered_count=len(discovered))

    logger.budget_state(budget)
    logger.tokens_summary(budget)
    console.print(
        f"[dim]Tokens: input={budget.input_tokens} output={budget.output_tokens} "
        f"cache_read={budget.cache_read_tokens} cache_create={budget.cache_creation_tokens} "
        f"total={budget.tokens_used}[/dim]"
    )
    console.print(f"[dim]log: {logger.path}[/dim]")
    console.print(f"[dim]token trace: {logger.tokens_path}[/dim]\n")
    logger.close()


@cli.command()
@click.argument("cypher")
def query(cypher: str):
    """
    Run a read-only Cypher query directly against the graph.

    Example:
        python main.py query "MATCH (n:Opportunity) RETURN n.title, n.url LIMIT 10"
    """
    if not verify_connection():
        console.print("[red]✗ Cannot connect to Neo4j.[/red]")
        sys.exit(1)

    results = safe_query(cypher)
    console.print_json(json.dumps(results, default=str))


@cli.command()
def status():
    """Show current graph statistics."""
    if not verify_connection():
        console.print("[red]✗ Cannot connect to Neo4j.[/red]")
        sys.exit(1)

    console.print("\n[bold]Knowledge Graph Status[/bold]\n")

    for label in ["Source", "Opportunity", "Person", "Event"]:
        result = safe_query(f"MATCH (n:{label}) RETURN count(n) AS total")
        total = result[0]["total"] if result else 0
        console.print(f"  {label:<15} {total:>5} nodes")

    # Recent additions (last 24h)
    from datetime import timedelta
    lookback = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
    recent = get_new_since(lookback)
    console.print()
    console.print("[dim]Added in last 24h:[/dim]")
    for label, nodes in recent.items():
        if nodes:
            console.print(f"  {label:<15} +{len(nodes)}")

    console.print()


@cli.command()
def sources():
    """List all sources in the graph."""
    if not verify_connection():
        console.print("[red]✗ Cannot connect to Neo4j.[/red]")
        sys.exit(1)

    results = safe_query(
        "MATCH (n:Source) RETURN n.name AS name, n.url AS url, n.type AS type, "
        "n.relevance AS relevance, n.relevance_rationale AS rationale, "
        "n.recurrence AS recurrence, n.last_checked AS last_checked "
        "ORDER BY n.relevance DESC"
    )

    console.print(f"\n[bold]Sources ({len(results)})[/bold]\n")
    for r in results:
        rel = r.get("relevance")
        score = f"{rel:.2f}" if isinstance(rel, (int, float)) else "—"
        rationale = r.get("rationale") or ""
        console.print(
            f"  [bold]{score}[/bold]  [bold]{r['name']}[/bold]  [dim]{r['type']}[/dim]\n"
            f"        {r['url']}"
            + (f"\n        [dim]{rationale}[/dim]" if rationale else "")
        )
    console.print()


@cli.command()
@click.option("--limit", default=20, help="Max opportunities to show.")
def opportunities(limit: int):
    """List opportunities in the graph, newest first."""
    if not verify_connection():
        console.print("[red]✗ Cannot connect to Neo4j.[/red]")
        sys.exit(1)

    results = safe_query(
        f"MATCH (o:Opportunity) "
        f"OPTIONAL MATCH (o)-[:HOSTED_BY]->(s:Source) "
        f"RETURN o.title AS title, o.type AS type, o.url AS url, "
        f"o.deadline AS deadline, s.name AS source "
        f"ORDER BY o.discovered_at DESC LIMIT {limit}"
    )

    console.print(f"\n[bold]Opportunities (newest {limit})[/bold]\n")
    for r in results:
        deadline = f"  [yellow]Deadline: {r['deadline']}[/yellow]" if r.get("deadline") else ""
        console.print(
            f"  [bold]{r['title']}[/bold]  [dim]{r['type']}[/dim]\n"
            f"  {r.get('source', 'unknown source')}{deadline}\n"
            f"  [link={r['url']}]{r['url']}[/link]\n"
        )


if __name__ == "__main__":
    cli()
