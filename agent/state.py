# agent/state.py

import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict):
    # ── Input (set once at start of run) ──────────────────────────────────────
    interest_profile: dict          # from config.INTEREST_PROFILE
    run_id: str                     # unique ID for this run (ISO timestamp)
    run_start: str                  # ISO timestamp of run start

    # ── Plan (set by plan_node) ────────────────────────────────────────────────
    focus_areas: list[str]          # refined focus for this run
    search_queries: list[str]       # queries for source discovery
    sources_to_process: list[str]   # source IDs queued for opportunity extraction
    plan_notes: str                 # free-text notes from plan_node

    # ── Discoveries within this run ────────────────────────────────────────────
    # These are populated by each node and passed forward.
    # The agent uses them to avoid re-scraping and to build context for later nodes.
    discovered_sources: list[dict]       # {id, name, url, type}
    discovered_opportunities: list[dict] # {id, title, url, type, source_id}
    discovered_people: list[dict]        # {id, name, role, affiliation}
    discovered_events: list[dict]        # {id, name, url, date}

    # ── Final output ──────────────────────────────────────────────────────────
    digest: dict                    # structured digest from write_digest_node
    digest_text: str                # human-readable formatted version

    # ── Error tracking ────────────────────────────────────────────────────────
    errors: Annotated[list[str], operator.add]
