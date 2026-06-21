# graph/operations.py
# All graph read/write operations used by agent tools.
# Uses MERGE to make all writes idempotent.

import hashlib
import json
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit
from graph.db import run_query, run_write


# ── Helpers ────────────────────────────────────────────────────────────────────

def normalize_url(url: str) -> str:
    """
    Canonicalise a URL into a stable dedup key.

    Collapses cosmetic variants so re-runs don't create near-duplicate nodes:
    lowercases the host, strips a trailing slash, drops the fragment, drops
    default ports (:80/:443), and canonicalises http/https to a single scheme.
    The result is used only as a dedup key (via make_id) — the original URL is
    still stored verbatim on the node.
    """
    parts = urlsplit(url.strip())
    orig_scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port
    is_default_port = (orig_scheme == "http" and port == 80) or (
        orig_scheme == "https" and port == 443
    )
    # Collapse http/https so the two variants dedup to one key.
    scheme = "https" if orig_scheme in ("http", "https") else orig_scheme
    netloc = host if (port is None or is_default_port) else f"{host}:{port}"
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def make_id(node_type: str, key: str) -> str:
    """Deterministic ID from type + key (usually URL or name)."""
    raw = f"{node_type}:{key.lower().strip()}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Node upserts ───────────────────────────────────────────────────────────────

def upsert_source(properties: dict) -> str:
    """Upsert a Source node. Returns node id."""
    if "id" not in properties:
        url = properties.get("url")
        key = normalize_url(url) if url else properties["name"]
        properties["id"] = make_id("Source", key)
    # discovered_at is written only on create so a re-upsert can't clobber it;
    # keep it out of $props (which is applied unconditionally via SET n += $props).
    discovered_at = properties.pop("discovered_at", None) or now_iso()

    run_write(
        """
        MERGE (n:Source {id: $id})
        ON CREATE SET n.discovered_at = $discovered_at
        SET n += $props
        """,
        {"id": properties["id"], "props": properties, "discovered_at": discovered_at},
    )
    return properties["id"]


def upsert_opportunity(properties: dict) -> str:
    """Upsert an Opportunity node. Returns node id."""
    if "id" not in properties:
        properties["id"] = make_id("Opportunity", properties.get("url") or properties["title"])
    if "discovered_at" not in properties:
        properties["discovered_at"] = now_iso()
    properties["last_seen"] = now_iso()
    if "is_active" not in properties:
        properties["is_active"] = True

    run_write(
        """
        MERGE (n:Opportunity {id: $id})
        SET n += $props
        """,
        {"id": properties["id"], "props": properties},
    )
    return properties["id"]


def upsert_person(properties: dict) -> str:
    """Upsert a Person node. Returns node id."""
    if "id" not in properties:
        key = properties.get("profile_url") or properties["name"]
        properties["id"] = make_id("Person", key)
    if "discovered_at" not in properties:
        properties["discovered_at"] = now_iso()

    run_write(
        """
        MERGE (n:Person {id: $id})
        SET n += $props
        """,
        {"id": properties["id"], "props": properties},
    )
    return properties["id"]


def upsert_event(properties: dict) -> str:
    """Upsert an Event node. Returns node id."""
    if "id" not in properties:
        key = properties.get("url") or properties["name"]
        properties["id"] = make_id("Event", key)
    if "discovered_at" not in properties:
        properties["discovered_at"] = now_iso()

    run_write(
        """
        MERGE (n:Event {id: $id})
        SET n += $props
        """,
        {"id": properties["id"], "props": properties},
    )
    return properties["id"]


UPSERT_DISPATCH = {
    "Source": upsert_source,
    "Opportunity": upsert_opportunity,
    "Person": upsert_person,
    "Event": upsert_event,
}


def upsert_node(node_type: str, properties: dict) -> str:
    """
    Generic upsert. node_type must be one of: Source, Opportunity, Person, Event.
    Returns the node id.
    """
    if node_type not in UPSERT_DISPATCH:
        raise ValueError(f"Unknown node type: {node_type}. Must be one of {list(UPSERT_DISPATCH)}")
    return UPSERT_DISPATCH[node_type](properties)


# ── Edge upserts ───────────────────────────────────────────────────────────────

VALID_EDGES = {
    ("Opportunity", "HOSTED_BY", "Source"),
    ("Person", "AFFILIATED_WITH", "Source"),
    ("Person", "POSTED", "Opportunity"),
    ("Person", "SUPERVISES", "Opportunity"),
    ("Event", "HOSTED_BY", "Source"),
    ("Person", "SPEAKING_AT", "Event"),
    ("Opportunity", "RELATED_TO", "Opportunity"),
    ("Person", "RELATED_TO", "Person"),
    ("Event", "RELATED_TO", "Opportunity"),
}


def upsert_edge(from_id: str, edge_type: str, to_id: str) -> bool:
    """
    Create a relationship between two nodes (by their id properties).
    Uses MERGE so duplicates are safe. Returns True on success.
    """
    # Look up the labels of both nodes
    result = run_query(
        """
        MATCH (a {id: $from_id}), (b {id: $to_id})
        RETURN labels(a)[0] AS from_label, labels(b)[0] AS to_label
        """,
        {"from_id": from_id, "to_id": to_id},
    )
    if not result:
        return False

    from_label = result[0]["from_label"]
    to_label = result[0]["to_label"]

    if (from_label, edge_type, to_label) not in VALID_EDGES:
        # Log but don't crash — agent may attempt slightly wrong edges
        print(f"  [warn] Edge ({from_label})-[{edge_type}]->({to_label}) not in schema, skipping.")
        return False

    run_write(
        f"""
        MATCH (a {{id: $from_id}}), (b {{id: $to_id}})
        MERGE (a)-[r:{edge_type}]->(b)
        SET r.created_at = coalesce(r.created_at, $now)
        """,
        {"from_id": from_id, "to_id": to_id, "now": now_iso()},
    )
    return True


# ── Query helpers ──────────────────────────────────────────────────────────────

def get_all_sources() -> list[dict]:
    return run_query("MATCH (n:Source) RETURN n")


def get_sources_not_checked_since(iso_timestamp: str) -> list[dict]:
    return run_query(
        """
        MATCH (n:Source)
        WHERE n.last_checked IS NULL OR n.last_checked < $ts
        RETURN n
        """,
        {"ts": iso_timestamp},
    )


def get_new_since(iso_timestamp: str) -> dict:
    """Return all nodes created after the given timestamp, grouped by type."""
    results = {}
    for label in ["Source", "Opportunity", "Person", "Event"]:
        rows = run_query(
            f"""
            MATCH (n:{label})
            WHERE n.discovered_at > $ts
            RETURN n
            """,
            {"ts": iso_timestamp},
        )
        results[label] = [r["n"] for r in rows]
    return results


def mark_source_checked(source_id: str):
    run_write(
        "MATCH (n:Source {id: $id}) SET n.last_checked = $now",
        {"id": source_id, "now": now_iso()},
    )


def safe_query(cypher: str) -> list[dict]:
    """
    Run a read-only Cypher query. Blocks write keywords as a basic safety measure.
    """
    upper = cypher.upper()
    blocked = ["CREATE ", "MERGE ", "SET ", "DELETE ", "REMOVE ", "DROP "]
    for kw in blocked:
        if kw in upper:
            return [{"error": f"Write keyword '{kw.strip()}' not allowed in safe_query."}]
    try:
        return run_query(cypher)
    except Exception as e:
        return [{"error": str(e)}]
