# digest/reporter.py
# Formats the digest dict produced by write_digest_node into human-readable output.

import json
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box
from datetime import datetime

console = Console()


def print_digest(digest: dict):
    """Pretty-print a digest dict to the terminal using Rich."""

    run_date = digest.get("run_date", "")
    if run_date:
        try:
            dt = datetime.fromisoformat(run_date)
            run_date = dt.strftime("%A %d %B %Y, %H:%M UTC")
        except ValueError:
            pass

    console.print()
    console.print(Panel.fit(
        f"[bold]Research Agent Daily Digest[/bold]\n[dim]{run_date}[/dim]",
        border_style="cyan",
    ))

    # Summary
    summary = digest.get("summary", "")
    if summary:
        console.print()
        console.print(f"[italic]{summary}[/italic]")

    # Graph stats
    stats = digest.get("graph_stats", {})
    if stats:
        console.print()
        console.print("[bold]Graph totals[/bold]")
        stat_line = "  ".join(
            f"[cyan]{k}:[/cyan] {v}" for k, v in stats.items()
        )
        console.print(f"  {stat_line}")

    # New opportunities
    opps = digest.get("new_opportunities", [])
    console.print()
    console.print(f"[bold green]New Opportunities ({len(opps)})[/bold green]")
    if opps:
        for opp in opps:
            title = opp.get("title", "Untitled")
            opp_type = opp.get("type", "")
            source = opp.get("source", "")
            url = opp.get("url", "")
            deadline = opp.get("deadline", "")
            why = opp.get("why_relevant", "")

            console.print(f"\n  [bold]{title}[/bold]  [dim]{opp_type}[/dim]")
            if source:
                console.print(f"  Source: {source}")
            if url:
                console.print(f"  URL: [link={url}]{url}[/link]")
            if deadline:
                console.print(f"  [yellow]Deadline: {deadline}[/yellow]")
            if why:
                console.print(f"  [dim]{why}[/dim]")
    else:
        console.print("  [dim]No new opportunities this run.[/dim]")

    # New sources
    sources = digest.get("new_sources", [])
    console.print()
    console.print(f"[bold blue]New Sources ({len(sources)})[/bold blue]")
    if sources:
        for s in sources:
            name = s.get("name") or s.get("properties", {}).get("name", "")
            url = s.get("url") or s.get("properties", {}).get("url", "")
            stype = s.get("type") or s.get("properties", {}).get("type", "")
            console.print(f"  • {name}  [dim]{stype}[/dim]  {url}")
    else:
        console.print("  [dim]No new sources this run.[/dim]")

    # New people
    people = digest.get("new_people", [])
    console.print()
    console.print(f"[bold magenta]New Connections ({len(people)})[/bold magenta]")
    if people:
        for p in people:
            name = p.get("name") or p.get("properties", {}).get("name", "")
            role = p.get("role") or p.get("properties", {}).get("role", "")
            affil = p.get("affiliation") or p.get("properties", {}).get("affiliation", "")
            profile_url = p.get("profile_url") or p.get("properties", {}).get("profile_url", "")
            line = f"  • [bold]{name}[/bold]"
            if role:
                line += f", {role}"
            if affil:
                line += f" @ {affil}"
            if profile_url:
                line += f"  [link={profile_url}]{profile_url}[/link]"
            console.print(line)
    else:
        console.print("  [dim]No new people this run.[/dim]")

    console.print()


def print_sources_summary(sources: list, discovered_count: int = None):
    """
    Print the Phase 1 end-of-run summary: how many sources were discovered this
    run, then all sources ranked by relevance (highest first) with score +
    rationale.

    `sources` is a list of dicts with at least name/url; relevance,
    relevance_rationale, and type are shown when present.
    """
    n_new = discovered_count if discovered_count is not None else len(sources)
    console.print()
    console.print(f"[bold green]Discovered {n_new} new source(s) this run.[/bold green]")

    def _rel(s):
        r = s.get("relevance")
        return r if isinstance(r, (int, float)) else -1.0

    ranked = sorted(sources, key=_rel, reverse=True)

    console.print()
    console.print(f"[bold blue]Sources ranked by relevance ({len(ranked)})[/bold blue]")
    if not ranked:
        console.print("  [dim]No sources in the graph.[/dim]")
        console.print()
        return

    for s in ranked:
        name = s.get("name", "(unnamed)")
        stype = s.get("type", "")
        url = s.get("url", "")
        relevance = s.get("relevance")
        rationale = s.get("relevance_rationale", "")
        score = f"{relevance:.2f}" if isinstance(relevance, (int, float)) else "—"
        console.print(
            f"\n  [bold]{score}[/bold]  [bold]{name}[/bold]  [dim]{stype}[/dim]"
        )
        if url:
            console.print(f"        [link={url}]{url}[/link]")
        if rationale:
            console.print(f"        [dim]{rationale}[/dim]")
    console.print()


def save_digest(digest: dict, path: str):
    """Save the digest as JSON to a file."""
    with open(path, "w") as f:
        json.dump(digest, f, indent=2)
    console.print(f"  [dim]Digest saved to {path}[/dim]")
