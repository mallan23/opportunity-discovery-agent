# agent/context.py
# Context-growth helpers for the discover-sources loop (Phase 1.5b).
#
# Two pure functions, both deliberately free of I/O so they unit-test cleanly:
#   - render_existing_sources: bound the existing-sources list injected into the
#     discover prompt to a capped set of names + a "(…and M more)" line.
#   - compact_search_results: shrink OLDER search_web tool results in a running
#     `messages` transcript down to {title, url}, keeping the most-recent batch at
#     full snippet detail so context grows slowly instead of re-sending everything.

import json
from typing import Any, Callable, Optional


# ── Existing-sources injection (bounded) ────────────────────────────────────────

def render_existing_sources(sources: list[dict], cap: int) -> str:
    """
    Render the names of sources already in the graph for prompt injection, capped
    at `cap`. Beyond the cap, append a single line noting how many more exist
    (server-side dedup makes the full list unnecessary for correctness).

    `sources` items are plain dicts; we use `name`, falling back to `url`/`id`.
    """
    if not sources:
        return "(none yet)"

    names = [
        (s.get("name") or s.get("url") or s.get("id") or "?")
        for s in sources
    ]
    shown = names[: max(cap, 0)]
    lines = [f"- {n}" for n in shown]

    remaining = len(names) - len(shown)
    if remaining > 0:
        lines.append(
            f"(…and {remaining} more; dedup is automatic, so focus on finding new ones)"
        )
    return "\n".join(lines)


# ── Transcript compaction ───────────────────────────────────────────────────────

def _block_type(block: Any) -> Optional[str]:
    if isinstance(block, dict):
        return block.get("type")
    return getattr(block, "type", None)


def _block_attr(block: Any, attr: str) -> Any:
    if isinstance(block, dict):
        return block.get(attr)
    return getattr(block, attr, None)


def _shrink_results(content: Any) -> Any:
    """Reduce a search_web tool_result payload to title/url only.

    Leaves non-list payloads (e.g. {"budget_exhausted": true} or {"error": ...})
    and unparseable content untouched.
    """
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return content
    if isinstance(data, list):
        reduced = [
            {"title": d.get("title", ""), "url": d.get("url", "")}
            for d in data
            if isinstance(d, dict)
        ]
        return json.dumps(reduced)
    return content


def compact_search_results(
    messages: list[dict],
    keep_recent_turns: int = 1,
    tool_name: str = "search_web",
) -> list[dict]:
    """
    Return a copy of `messages` in which OLDER `tool_name` tool results are shrunk
    to {title, url}. The most-recent `keep_recent_turns` batches of those results
    are left at full detail (the model is about to judge them).

    Only the *text* of `tool_result` blocks is shrunk — block structure and
    `tool_use_id`s are preserved, so tool_use↔tool_result pairing stays valid.
    Assistant turns and non-search tool results (e.g. upsert acks) are untouched.
    """
    # 1. Map tool_use_id -> tool name from assistant tool_use blocks.
    id_to_name: dict[str, str] = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if _block_type(block) == "tool_use":
                bid = _block_attr(block, "id")
                if bid is not None:
                    id_to_name[bid] = _block_attr(block, "name")

    def _is_target_result(block: Any) -> bool:
        return (
            isinstance(block, dict)
            and block.get("type") == "tool_result"
            and id_to_name.get(block.get("tool_use_id")) == tool_name
        )

    # 2. Indices of user messages that carry target tool results (one per batch).
    batch_indices = [
        i for i, m in enumerate(messages)
        if m.get("role") == "user"
        and isinstance(m.get("content"), list)
        and any(_is_target_result(b) for b in m["content"])
    ]

    # 3. Keep the most-recent batches full; compact the rest.
    keep = set(batch_indices[-keep_recent_turns:]) if keep_recent_turns > 0 else set()
    to_compact = set(batch_indices) - keep
    if not to_compact:
        return messages  # nothing to do — return the original reference

    # 4. Rebuild only the messages that need compacting (shallow-copy those).
    new_messages: list[dict] = []
    for i, m in enumerate(messages):
        if i not in to_compact:
            new_messages.append(m)
            continue
        new_content = [
            {**b, "content": _shrink_results(b.get("content"))} if _is_target_result(b) else b
            for b in m["content"]
        ]
        new_messages.append({**m, "content": new_content})
    return new_messages
