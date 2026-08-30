from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable


ProgressCallback = Callable[[str, str], None]


class ThinkingTimedOut(TimeoutError):
    def __init__(self, limit_seconds: float):
        self.limit_seconds = limit_seconds
        minutes = limit_seconds / 60
        limit = f"{minutes:g} minutes" if minutes >= 1 else f"{limit_seconds:g} seconds"
        super().__init__(f"Model thinking exceeded the {limit} limit")


def read_chat_stream(
    response,
    on_progress: ProgressCallback | None = None,
    thinking_timeout: float | None = None,
) -> dict:
    """Read an Ollama NDJSON chat response and combine its streamed message."""
    if not isinstance(response, Iterable):
        return json.loads(response.read().decode("utf-8"))

    deadline = time.monotonic() + thinking_timeout if thinking_timeout is not None else None
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    final_event: dict = {}
    response_started = False
    answer_started = False
    if deadline is not None:
        _set_timeout(response, thinking_timeout)

    try:
        for raw_line in response:
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8")
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            event = json.loads(raw_line)
            final_event = event
            message = event.get("message")
            if not isinstance(message, dict):
                message = {}
            thinking = message.get("thinking", event.get("thinking", ""))
            content = message.get("content", event.get("response", ""))
            if isinstance(thinking, str) and thinking:
                thinking_parts.append(thinking)
                if on_progress is not None:
                    on_progress("thinking", thinking)
                response_started = True
            if isinstance(content, str) and content:
                content_parts.append(content)
                if on_progress is not None:
                    on_progress("content", content)
                response_started = True
                answer_started = True
            if answer_started:
                _disable_timeout(response)
            elif deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ThinkingTimedOut(thinking_timeout)
                _set_timeout(response, remaining)
            elif response_started:
                _disable_timeout(response)
    except TimeoutError as exc:
        if deadline is not None and not answer_started:
            raise ThinkingTimedOut(thinking_timeout) from exc
        raise

    if not final_event:
        raise ValueError("Ollama returned no streaming response")
    combined_message = dict(final_event.get("message") or {})
    combined_message["role"] = "assistant"
    combined_message["content"] = "".join(content_parts)
    if thinking_parts:
        combined_message["thinking"] = "".join(thinking_parts)
    final_event["message"] = combined_message
    return final_event


def _disable_timeout(response) -> None:
    """Disable the socket read timeout after generation has visibly started."""
    try:
        response.fp.raw._sock.settimeout(None)
    except (AttributeError, OSError):
        pass


def _set_timeout(response, timeout: float) -> None:
    """Limit the current stream read to the remaining thinking time."""
    try:
        response.fp.raw._sock.settimeout(max(0.001, timeout))
    except (AttributeError, OSError):
        pass
