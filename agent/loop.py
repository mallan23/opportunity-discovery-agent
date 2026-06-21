# agent/loop.py
# The shared tool-calling loop used by every node.
# Handles the full ReAct cycle: think → tool call → result → repeat → respond.

import config
from agent.tools import make_tool_executor, get_tools


# Prompt caching: the system prompt + tool schemas are identical on every turn
# of a node's loop, so we mark them with a cache breakpoint. Anthropic caches
# the prefix (tools → system) and re-reads it at ~10% cost on turns 2..N (5-min
# TTL, refreshed on each hit). The growing message history stays uncached.
_CACHE_CONTROL = {"type": "ephemeral"}


def _cacheable_system(system_prompt: str):
    """System prompt as a single cached text block."""
    return [{"type": "text", "text": system_prompt, "cache_control": _CACHE_CONTROL}]


def _cacheable_tools(tools):
    """Copy tools and put a cache breakpoint on the last one (caches all tools).

    Copies are made so the shared ALL_TOOLS schemas are never mutated.
    """
    if not tools:
        return tools
    cached = [dict(t) for t in tools]
    cached[-1] = {**cached[-1], "cache_control": _CACHE_CONTROL}
    return cached


def _text_of(response) -> str:
    """Join the text blocks of a model response."""
    return " ".join(
        block.text for block in response.content if hasattr(block, "text")
    )


def _record_turn(ctx, response, *, turn, system_prompt, tools, messages) -> None:
    """
    Accumulate this turn's token usage onto the budget, log the budget counters,
    and append a record to the per-run token trace (.tokens.jsonl).
    """
    usage = getattr(response, "usage", None)
    in_tok = (getattr(usage, "input_tokens", 0) or 0) if usage is not None else 0
    out_tok = (getattr(usage, "output_tokens", 0) or 0) if usage is not None else 0
    cache_read = (getattr(usage, "cache_read_input_tokens", 0) or 0) if usage is not None else 0
    cache_creation = (getattr(usage, "cache_creation_input_tokens", 0) or 0) if usage is not None else 0

    ctx.budget.add_usage(in_tok, out_tok, cache_read, cache_creation)

    if ctx.logger is not None:
        ctx.logger.budget_state(ctx.budget)
        ctx.logger.token_call(
            turn=turn, input_tokens=in_tok, output_tokens=out_tok,
            cache_read=cache_read, cache_creation=cache_creation,
            model=config.MODEL, stop_reason=getattr(response, "stop_reason", None),
            # system/tools are static across the loop — dump once (turn 1).
            system=system_prompt if turn == 1 else None,
            tools=tools if turn == 1 else None,
            messages=messages,
            response_content=getattr(response, "content", None),
        )


def run_agent_loop(
    system_prompt: str,
    user_message: str,
    ctx,
    tool_names: list[str] = None,
    max_iterations: int = None,
    verbose: bool = True,
    compact_fn=None,
) -> tuple[str, list[dict]]:
    """
    Run a full tool-calling loop with Claude, bound to a RunContext.

    Args:
        system_prompt: The node's behavioural instructions.
        user_message: The initial user message (context + task).
        ctx: RunContext supplying the client, tool callables, and budget.
        tool_names: Subset of tools to make available. None = all tools.
        max_iterations: Override the global max.
        verbose: Print tool calls as they happen.
        compact_fn: Optional `messages -> messages` hook applied just before each
            model call, used to bound context growth (e.g. shrinking older tool
            results). Default None = the transcript is sent unchanged.

    Returns:
        (final_text_response, list_of_tool_call_records)
        tool_call_records = [{name, inputs, result}, ...]

    Cost control: after each model turn the response's token usage is added to
    ctx.budget. If the cumulative total reaches ctx.budget.max_tokens the loop
    stops immediately and returns the accumulated text — it does NOT make the
    extra "please summarise" call (that call is itself full-context and would
    blow the budget further).
    """
    max_iter = max_iterations or config.MAX_TOOL_LOOP_ITERATIONS
    tools = get_tools(tool_names)
    cached_system = _cacheable_system(system_prompt)
    cached_tools = _cacheable_tools(tools)
    execute = make_tool_executor(ctx)
    messages = [{"role": "user", "content": user_message}]
    tool_log = []
    last_text = ""
    iteration = 0

    while iteration < max_iter:
        iteration += 1

        # Bound context growth (e.g. shrink older tool results) before sending.
        if compact_fn is not None:
            messages = compact_fn(messages)

        response = ctx.client.messages.create(
            model=config.MODEL,
            max_tokens=config.MAX_TOKENS,
            system=cached_system,
            tools=cached_tools,
            messages=messages,
        )
        # Record usage BEFORE appending the assistant turn, so the trace's
        # `messages` reflects exactly what was sent on this call.
        _record_turn(ctx, response, turn=iteration,
                     system_prompt=cached_system, tools=cached_tools, messages=messages)

        # Accumulate assistant message
        messages.append({"role": "assistant", "content": response.content})

        text = _text_of(response)
        if text:
            last_text = text

        if response.stop_reason == "end_turn":
            return text, tool_log

        # Token hard stop: stop immediately, without executing more tools or
        # making the extra summarise call.
        if ctx.budget.tokens_exhausted():
            return last_text, tool_log

        if response.stop_reason != "tool_use":
            # Unexpected stop reason — return what we have
            return text, tool_log

        # Process tool calls
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            tool_name = block.name
            tool_input = block.input

            if verbose:
                print(f"  → tool: {tool_name}({_summarise_input(tool_input)})")

            result = execute(tool_name, tool_input)
            tool_log.append({"name": tool_name, "inputs": tool_input, "result": result})

            if ctx.logger is not None:
                ctx.logger.tool_call(tool_name, tool_input, result)

            if verbose:
                print(f"    ✓ {result[:120]}{'...' if len(result) > 120 else ''}")

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                }
            )

        # Feed results back
        messages.append({"role": "user", "content": tool_results})

    # Hit iteration limit — ask for a summary of progress, but only if there is
    # token budget left for the extra (full-context) call.
    if ctx.budget.tokens_exhausted():
        return last_text, tool_log

    messages.append({
        "role": "user",
        "content": (
            "You have reached the maximum number of tool calls for this node. "
            "Please summarise what you have found and done so far as your final response."
        ),
    })
    if compact_fn is not None:
        messages = compact_fn(messages)
    response = ctx.client.messages.create(
        model=config.MODEL,
        max_tokens=config.MAX_TOKENS,
        system=cached_system,
        messages=messages,
    )
    _record_turn(ctx, response, turn=iteration + 1,
                 system_prompt=cached_system, tools=None, messages=messages)
    return _text_of(response), tool_log


def _summarise_input(inp: dict) -> str:
    """Short human-readable summary of tool input for logging."""
    if "query" in inp:
        return f'query="{inp["query"]}"'
    if "url" in inp:
        return f'url="{inp["url"][:60]}"'
    if "cypher" in inp:
        return f'cypher="{inp["cypher"][:60]}"'
    if "node_type" in inp:
        props = inp.get("properties", {})
        name = props.get("name") or props.get("title") or ""
        return f'{inp["node_type"]} "{name}"'
    return str(inp)[:80]
