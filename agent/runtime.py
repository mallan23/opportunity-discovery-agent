# agent/runtime.py
# Per-run state structures injected into the graph: RunBudget (genuine cost
# bounding) and RunContext (the client + tool callables + budget + logger).
#
# These live OUTSIDE the LangGraph AgentState TypedDict on purpose: they are
# mutable, run-scoped objects (counters, clients) that don't belong in merged
# graph state. RunContext is built once per run and bound into each node.

from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class RunBudget:
    """
    Caps the two distinct cost vectors of a run:

      1. External API calls (Tavily/Firecrawl $$) — gated by can_search /
         can_scrape / can_upsert_source in the per-run tool executor.
      2. Tokens (Anthropic $$, the dominant vector) — accumulated after every
         model turn via add_tokens; the loop hard-stops once tokens_exhausted().
    """
    max_searches: int
    max_scrapes: int
    max_sources: int
    max_iterations: int
    max_tokens: int
    # Run-scoped derivation/clamp caps (not call counters): max_queries caps
    # deterministic query derivation in plan_node; max_results clamps the
    # results-per-search the model may request.
    max_queries: int = 3
    max_results: int = 5
    # Soft target surfaced to the model as a stopping guide (NOT a hard stop —
    # the model may stop below it on quality, or exceed it while quality holds;
    # max_sources is the hard rail). Default mirrors config.TARGET_SOURCES_PER_RUN.
    target_sources: int = 20

    searches_used: int = 0
    scrapes_used: int = 0
    sources_upserted: int = 0
    tokens_used: int = 0

    # Per-category token totals (diagnostics). tokens_used stays the hard-stop
    # driver (input + output); cache_* are recorded for when caching is enabled.
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    def can_search(self) -> bool:
        return self.searches_used < self.max_searches

    def can_scrape(self) -> bool:
        return self.scrapes_used < self.max_scrapes

    def can_upsert_source(self) -> bool:
        return self.sources_upserted < self.max_sources

    def add_tokens(self, n: int) -> None:
        self.tokens_used += n

    def add_usage(self, input_tokens: int, output_tokens: int,
                  cache_read: int = 0, cache_creation: int = 0) -> None:
        """Accumulate one model turn's token usage across all categories."""
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cache_read_tokens += cache_read
        self.cache_creation_tokens += cache_creation
        self.tokens_used += input_tokens + output_tokens

    def tokens_exhausted(self) -> bool:
        return self.tokens_used >= self.max_tokens


@dataclass
class RunContext:
    """
    Everything a node needs to execute a run, injected once per run.

    client    : anthropic.Anthropic OR a StubClient (step 7).
    search_fn : real Tavily wrapper OR a stub — signature (query, max_results).
    scrape_fn : real Firecrawl wrapper OR a stub — signature (url,).
    budget    : the per-run RunBudget.
    logger    : RunLogger (step 8).
    """
    client: Any
    search_fn: Callable
    scrape_fn: Callable
    budget: RunBudget
    logger: Optional[Any] = None


def build_run_context(budget: RunBudget, *, dry_run: bool = False, logger=None) -> RunContext:
    """
    Build a RunContext for a run.

    dry_run=True swaps in the StubClient + stub search/scrape callables so the
    run makes zero external API calls and spends zero tokens. dry_run=False
    wires the real Anthropic client and the Tavily/Firecrawl tool wrappers.

    Imports are deferred so that merely importing this module never constructs an
    Anthropic client or requires API keys.
    """
    if dry_run:
        from agent.stubs import StubClient, stub_search, stub_scrape
        return RunContext(
            client=StubClient(),
            search_fn=stub_search,
            scrape_fn=stub_scrape,
            budget=budget,
            logger=logger,
        )

    import anthropic
    import config
    from agent.tools import search_web, scrape_page
    return RunContext(
        client=anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY),
        search_fn=search_web,
        scrape_fn=scrape_page,
        budget=budget,
        logger=logger,
    )
