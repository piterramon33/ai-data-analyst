"""The agent loop.

``AnalystAgent.ask()`` sends the question to Claude with the tool definitions,
runs whatever tools Claude asks for, feeds the results back, and repeats until
Claude answers. It is a generator: each step is yielded as an event so a UI can
render the work as it happens.

The loop is written by hand (rather than using an SDK helper) so every decision
is visible: when to stop, how tool failures are reported, how the history is
kept.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import anthropic

from .datasource import DataSource, schema_text
from .prompts import build_system
from .store import ResultStore
from .tools import ToolExecutor, ToolOutcome, tool_definitions

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
EFFORT_LEVELS = ["low", "medium", "high", "xhigh", "max"]
MAX_TOKENS = 16_000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
NO_CREDENTIALS = "No valid Anthropic credentials. Run `ant auth login` or set ANTHROPIC_API_KEY, then ask again."


# -- events yielded to the caller -------------------------------------------- #


@dataclass
class TextEvent:
    """Text Claude wrote (commentary between tool calls, or the final answer)."""

    text: str


@dataclass
class ToolCallEvent:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ToolResultEvent:
    id: str
    name: str
    outcome: ToolOutcome


@dataclass
class DoneEvent:
    answer: str
    stop_reason: str
    steps: int
    usage: dict[str, int] = field(default_factory=dict)
    error: str | None = None


Event = TextEvent | ToolCallEvent | ToolResultEvent | DoneEvent


# -- the agent ---------------------------------------------------------------- #


class AnalystAgent:
    def __init__(
        self,
        source: DataSource,
        client: Any | None = None,
        model: str | None = None,
        effort: str | None = None,
        max_steps: int = 15,
        use_fallbacks: bool | None = None,
        allow_python: bool = True,
    ) -> None:
        self.source = source
        self.store = ResultStore()
        # allow_python=False removes the code-execution tool entirely. A public
        # deployment needs that: generated code runs on the host, next to its secrets.
        self.tools = tool_definitions(allow_python)
        self.executor = ToolExecutor(source, self.store, allow_python=allow_python)
        # Anthropic() reads credentials from the environment (ANTHROPIC_API_KEY
        # or an `ant auth login` profile). Tests pass a scripted fake instead.
        self.client = client or anthropic.Anthropic()
        self.model = model or os.getenv("ANALYST_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.getenv("ANALYST_EFFORT", DEFAULT_EFFORT)
        self.max_steps = max_steps
        if use_fallbacks is None:
            use_fallbacks = os.getenv("ANALYST_FALLBACKS", "on").lower() not in ("off", "0", "false")
        self.use_fallbacks = use_fallbacks
        # Built once per data source so the prompt prefix stays byte-identical
        # between requests, which is what lets prompt caching work.
        self.system = build_system(schema_text(source), allow_python=allow_python)
        # Append-only. Assistant turns are stored exactly as returned (including
        # thinking blocks); the API needs them back unchanged.
        self.messages: list[dict[str, Any]] = []

    def _request(self) -> Any:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": self.system,
            "tools": self.tools,
            "messages": self.messages,
            "output_config": {"effort": self.effort},
            # Cache the growing prefix: each loop iteration re-sends the history.
            "cache_control": {"type": "ephemeral"},
        }
        if self.use_fallbacks:
            # If a safety classifier declines the request, the API re-runs it on
            # a fallback model within the same call instead of just stopping.
            return self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **params)
        return self.client.messages.create(**params)

    def ask(self, question: str) -> Iterator[Event]:
        self.messages.append({"role": "user", "content": question})
        usage: dict[str, int] = {}
        answer_parts: list[str] = []
        stop_reason, error, steps = "end_turn", None, 0

        while True:
            if steps >= self.max_steps:
                stop_reason = "step_limit"
                error = f"Stopped after {self.max_steps} steps without a final answer. Try a narrower question."
                break
            steps += 1

            try:
                response = self._request()
            except anthropic.AuthenticationError:
                stop_reason, error = "api_error", NO_CREDENTIALS
                break
            except TypeError as exc:
                # The SDK raises a plain TypeError when it finds no credentials at all.
                if "authentication" not in str(exc).lower():
                    raise
                stop_reason, error = "api_error", NO_CREDENTIALS
                break
            except anthropic.RateLimitError:
                stop_reason, error = "api_error", "Rate limited by the API. Wait a moment and ask again."
                break
            except anthropic.APIStatusError as exc:
                stop_reason, error = "api_error", f"API error {exc.status_code}: {exc.message}"
                break
            except anthropic.APIConnectionError:
                stop_reason, error = "api_error", "Could not reach the Anthropic API. Check your connection."
                break
            except anthropic.AnthropicError as exc:
                stop_reason, error = "api_error", f"{type(exc).__name__}: {exc}"
                break

            _add_usage(usage, getattr(response, "usage", None))
            stop_reason = response.stop_reason
            if response.content:  # a refusal can come back empty; an empty turn would be rejected later
                self.messages.append({"role": "assistant", "content": response.content})

            answer_parts = []
            for block in response.content:
                if block.type == "text" and block.text.strip():
                    answer_parts.append(block.text)
                    yield TextEvent(block.text)

            tool_calls = [b for b in response.content if b.type == "tool_use"]

            if stop_reason == "pause_turn":
                continue  # a server-side pause: re-send as-is and the turn resumes

            if tool_calls:
                # Every tool_use block must get a tool_result, in one user message.
                results = []
                for call in tool_calls:
                    yield ToolCallEvent(call.id, call.name, call.input)
                    if stop_reason == "tool_use":
                        outcome = self.executor.execute(call.name, call.input)
                    else:  # cut off mid-call (e.g. max_tokens): input may be incomplete
                        outcome = ToolOutcome("Not run: the response was cut off before this call finished.", True)
                    yield ToolResultEvent(call.id, call.name, outcome)
                    result = {"type": "tool_result", "tool_use_id": call.id, "content": outcome.content}
                    if outcome.is_error:
                        result["is_error"] = True
                    results.append(result)
                self.messages.append({"role": "user", "content": results})
                if stop_reason == "tool_use":
                    continue

            if stop_reason == "refusal":
                error = "The model declined this request."
            elif stop_reason == "max_tokens":
                error = "The response hit the output limit and may be incomplete."
            break

        yield DoneEvent("\n\n".join(answer_parts), stop_reason, steps, usage, error)

    def close(self) -> None:
        self.store.close()


def _add_usage(total: dict[str, int], usage: Any) -> None:
    for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
        total[key] = total.get(key, 0) + (getattr(usage, key, 0) or 0)
