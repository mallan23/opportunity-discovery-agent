# agent/run_logger.py
# Verbose per-run logger. Writes a complete, timestamped trace of a run to
# logs/run_<run_id>.log for self-debugging, and optionally echoes key events to
# the terminal. One RunLogger is created per run and shared across all nodes via
# the RunContext.

import json
import os
from datetime import datetime, timezone


def _sanitize(run_id: str) -> str:
    """Make a run_id safe for use in a filename (ISO timestamps contain ':')."""
    return run_id.replace(":", "-").replace("+", "").replace(" ", "_")


def _truncate(text: str, limit: int = 500) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "…"


def _summarise_inputs(inputs: dict) -> str:
    """Compact one-line view of tool inputs (full URLs/cypher truncated)."""
    if not isinstance(inputs, dict):
        return _truncate(inputs, 200)
    parts = []
    for k, v in inputs.items():
        parts.append(f"{k}={_truncate(json.dumps(v, default=str), 200)}")
    return ", ".join(parts)


def _json_default(o):
    """
    JSON encoder fallback so the token trace can serialise Anthropic SDK content
    blocks (text / tool_use) that live inside the assistant messages and the
    response. Anything else degrades to its string form rather than erroring.
    """
    block_type = getattr(o, "type", None)
    if block_type == "text":
        return {"type": "text", "text": getattr(o, "text", "")}
    if block_type == "tool_use":
        return {
            "type": "tool_use",
            "id": getattr(o, "id", None),
            "name": getattr(o, "name", None),
            "input": getattr(o, "input", None),
        }
    return str(o)


class RunLogger:
    """
    Verbose per-run logger.

    File: every event, timestamped (UTC). Terminal: optional concise echo of
    node transitions and errors (tool-call detail stays in the file to keep the
    terminal readable — the Rich node output already covers the headline view).
    """

    def __init__(self, run_id: str, log_dir: str = "logs", console=None,
                 debug_payloads: bool = False):
        os.makedirs(log_dir, exist_ok=True)
        self.run_id = run_id
        base = os.path.join(log_dir, f"run_{_sanitize(run_id)}")
        self.path = f"{base}.log"
        self.tokens_path = f"{base}.tokens.jsonl"
        self._fh = open(self.path, "a", encoding="utf-8")
        self._tok = open(self.tokens_path, "a", encoding="utf-8")
        self.console = console
        self.debug_payloads = debug_payloads
        self.current_node = None
        # Per-call token totals, for the end-of-run summary in the main log.
        self._call_inputs = []
        self._call_outputs = []

    # ── low-level ──────────────────────────────────────────────────────────────

    def _write(self, line: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        self._fh.write(f"{ts}  {line}\n")
        self._fh.flush()

    def _echo(self, line: str) -> None:
        if self.console is not None:
            self.console.print(f"[dim]{line}[/dim]")

    # ── structured events ────────────────────────────────────────────────────────

    def run_config(self, caps: dict) -> None:
        self._write(f"RUN START run_id={self.run_id}")
        self._write(f"CONFIG {json.dumps(caps, default=str)}")

    def node_enter(self, name: str) -> None:
        self.current_node = name
        self._write(f"NODE ENTER {name}")

    def node_exit(self, name: str, summary: str = "") -> None:
        self._write(f"NODE EXIT  {name} {summary}".rstrip())

    def tool_call(self, name: str, inputs: dict, result: str) -> None:
        self._write(
            f"TOOL {name}  inputs=[{_summarise_inputs(inputs)}]  "
            f"result={_truncate(result)}"
        )

    def source_upserted(self, source_id: str, relevance, rationale: str) -> None:
        self._write(
            f"SOURCE upsert id={source_id} relevance={relevance} "
            f"rationale={_truncate(rationale, 200)}"
        )

    def budget_state(self, budget) -> None:
        self._write(
            f"BUDGET searches={budget.searches_used}/{budget.max_searches} "
            f"scrapes={budget.scrapes_used}/{budget.max_scrapes} "
            f"sources={budget.sources_upserted}/{budget.max_sources} "
            f"tokens={budget.tokens_used}/{budget.max_tokens}"
        )

    def error(self, message: str, exc: BaseException = None) -> None:
        self._write(f"ERROR {message}")
        if exc is not None:
            import traceback
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self._write("TRACEBACK\n" + tb)
        self._echo(f"error: {message}")

    def event(self, message: str) -> None:
        self._write(message)

    # ── token trace (separate .tokens.jsonl file) ───────────────────────────────

    def token_call(self, *, turn, input_tokens, output_tokens,
                   cache_read=0, cache_creation=0, model=None, stop_reason=None,
                   system=None, tools=None, messages=None, response_content=None):
        """
        Append one model-call record to the .tokens.jsonl trace.

        Default: just the numeric usage. With debug_payloads=True, also dump the
        exact request (system/tools on turn 1; messages every turn) and the
        response content — the heavy "what was actually sent/received" payload,
        kept out of the readable main log on purpose.
        """
        self._call_inputs.append(input_tokens)
        self._call_outputs.append(output_tokens)

        record = {
            "turn": turn,
            "node": self.current_node,
            "model": model,
            "stop_reason": stop_reason,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_creation,
        }
        if self.debug_payloads:
            request = {}
            if system is not None:
                request["system"] = system
            if tools is not None:
                request["tools"] = tools
            if messages is not None:
                request["messages"] = messages
            record["request"] = request
            record["response"] = response_content

        self._tok.write(json.dumps(record, default=_json_default) + "\n")
        self._tok.flush()

    def tokens_summary(self, budget) -> None:
        """Write the concise end-of-run token totals to the MAIN log."""
        self._write(
            f"TOKENS SUMMARY  calls={len(self._call_inputs)}  "
            f"input={budget.input_tokens}  output={budget.output_tokens}  "
            f"cache_read={budget.cache_read_tokens}  "
            f"cache_create={budget.cache_creation_tokens}  total={budget.tokens_used}"
        )
        self._write(
            f"TOKENS PER-CALL  output={self._call_outputs}  input={self._call_inputs}"
        )

    def close(self) -> None:
        if not self._fh.closed:
            self._write("RUN END")
            self._fh.close()
        if not self._tok.closed:
            self._tok.close()
