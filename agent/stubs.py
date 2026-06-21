# agent/stubs.py
# Dev/test doubles used by --dry-run and the node test (step 12):
#   - StubClient: a drop-in for anthropic.Anthropic that returns scripted (or
#     default) responses reporting ZERO token usage, so a dry-run spends nothing.
#   - stub_search / stub_scrape: canned tool callables that never touch
#     Tavily / Firecrawl.

import json
from types import SimpleNamespace


# ── Response/block builders (shape-compatible with the Anthropic SDK) ───────────

class StubTextBlock:
    type = "text"

    def __init__(self, text: str):
        self.text = text


class StubToolUseBlock:
    type = "tool_use"

    def __init__(self, id: str, name: str, input: dict):
        self.id = id
        self.name = name
        self.input = input


def stub_response(content, stop_reason="end_turn", input_tokens=0, output_tokens=0):
    """Build a response object with the attributes run_agent_loop reads."""
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


# ── StubClient ──────────────────────────────────────────────────────────────────

class _StubMessages:
    def __init__(self, owner: "StubClient"):
        self._owner = owner

    def create(self, **kwargs):
        return self._owner._next()


class StubClient:
    """
    Drop-in replacement for anthropic.Anthropic.

    Pass a `script` (list of stub_response objects) to drive the loop
    deterministically; once exhausted (or if no script is given) it returns a
    default end_turn text response. Every response reports zero token usage.
    """

    def __init__(self, script=None):
        self._script = list(script) if script else []
        self.calls = 0
        self.messages = _StubMessages(self)

    def _next(self):
        self.calls += 1
        if self._script:
            return self._script.pop(0)
        return stub_response([StubTextBlock("[dry-run] no-op response")])


# ── Stub tool callables ─────────────────────────────────────────────────────────

def stub_search(query: str, max_results: int = 5) -> str:
    """Canned search result — no Tavily call."""
    return json.dumps([
        {
            "title": "[stub] search result",
            "url": "https://example.com/stub",
            "content": f"stubbed result for query: {query}",
        }
    ])


def stub_scrape(url: str) -> str:
    """Canned scrape result — no Firecrawl call."""
    return json.dumps({"url": url, "content": "[stub] scraped content"})
