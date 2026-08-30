from __future__ import annotations

from dataclasses import dataclass
import ast
import json
import re
import threading
from collections.abc import Callable
from urllib import error, request

from maze_ollama.streaming import read_chat_stream


@dataclass(frozen=True)
class Action:
    kind: str
    steps: int = 1


class InvalidModelOutput(ValueError):
    def __init__(self, message: str, raw_output: str):
        super().__init__(message)
        self.raw_output = raw_output


class GenerationCancelled(RuntimeError):
    pass


class OllamaNavigator:
    SYSTEM_PROMPT = (
        "You are an expert maze player. Your goal is to reach the maze exit.\n"
        "You can see the distance to the wall ahead, any visible start or goal directly ahead, "
        "and whether walls are immediately beside you.\n"
        "You may move forward only 1 step at a time. Do not move forward when a wall is directly "
        "ahead, or you will collide with it.\n"
        "Return exactly one JSON object without any explanation:\n"
        '{"action":"left"}, {"action":"right"}, or {"action":"forward"}\n'
        "The key must be action, and its value must be left, right, or forward.\n"
        "left/right rotates 90 degrees in that direction; forward moves 1 step in the current direction."
    )
    ACTION_SCHEMA = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["left", "right", "forward"],
            }
        },
        "required": ["action"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        model: str = "llama3.2",
        host: str = "http://localhost:11434",
        timeout: float = 30,
        num_ctx: int = 4096,
        thinking_timeout: float = 600,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.url = self.host + "/api/chat"
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.thinking_timeout = thinking_timeout
        self.messages: list[dict] = []
        self._response_lock = threading.Lock()
        self._active_response = None
        self._cancel_event = threading.Event()

    def decide(
        self,
        front_distance: int,
        landmarks: dict[str, int] | None = None,
        side_walls: dict[str, bool] | None = None,
        collision_feedback: bool = False,
        current_position: tuple[int, int] | None = None,
        heading: str | None = None,
        model_feedback: str | None = None,
        on_progress: Callable[[str, str], None] | None = None,
        path_side_walls: list[dict[str, bool]] | None = None,
    ) -> Action:
        observation = self._build_observation(
            front_distance,
            landmarks,
            side_walls,
            collision_feedback,
            current_position,
            heading,
            not self.messages,
            path_side_walls,
        )
        new_messages = []
        if not self.messages:
            new_messages.append({"role": "system", "content": self.SYSTEM_PROMPT})
        if model_feedback:
            new_messages.append({"role": "system", "content": f"[Correction] {model_feedback}"})
        new_messages.append({"role": "user", "content": observation})
        body = {
            "model": self.model,
            "messages": [*self.messages, *new_messages],
            "stream": True,
            "shift": True,
            "format": self.ACTION_SCHEMA,
            "options": {
                "num_ctx": self.num_ctx,
                "num_keep": 512,
                "num_predict": -1,
            },
        }
        payload = json.dumps(body).encode()
        req = request.Request(self.url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                with self._response_lock:
                    self._active_response = response
                try:
                    if self._cancel_event.is_set():
                        raise GenerationCancelled("Model generation was stopped")
                    result = read_chat_stream(response, on_progress, self.thinking_timeout)
                    if self._cancel_event.is_set():
                        raise GenerationCancelled("Model generation was stopped")
                finally:
                    with self._response_lock:
                        if self._active_response is response:
                            self._active_response = None
        except error.HTTPError as exc:
            raise RuntimeError(_http_error_message(exc)) from exc
        self.messages.extend(new_messages)
        self.messages.append(_assistant_history_message(result))
        response_text = _extract_response_text(result)
        return parse_action(response_text)

    def prepare_generation(self) -> None:
        """Arm this navigator for a new request before its worker thread starts."""
        self._cancel_event.clear()

    def stop_generation(self) -> None:
        """Interrupt the active stream and send Ollama's official model stop request."""
        self._cancel_event.set()
        with self._response_lock:
            response = self._active_response
        if response is not None:
            try:
                response.close()
            except (OSError, ValueError):
                pass

        body = {"model": self.model, "keep_alive": 0, "stream": False}
        req = request.Request(
            self.host + "/api/generate",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with request.urlopen(req, timeout=self.timeout) as stop_response:
            stop_response.read()

    def build_prompt(
        self,
        front_distance: int,
        landmarks: dict[str, int] | None = None,
        side_walls: dict[str, bool] | None = None,
        collision_feedback: bool = False,
        current_position: tuple[int, int] | None = None,
        heading: str | None = None,
        model_feedback: str | None = None,
        path_side_walls: list[dict[str, bool]] | None = None,
    ) -> str:
        """Build the user-visible representation of the next chat messages."""
        sections = []
        if not self.messages:
            sections.append(self.SYSTEM_PROMPT)
        if model_feedback:
            sections.append(f"[Correction] {model_feedback}")
        sections.append(
            self._build_observation(
                front_distance,
                landmarks,
                side_walls,
                collision_feedback,
                current_position,
                heading,
                not self.messages,
                path_side_walls,
            )
        )
        return "\n".join(sections)

    def _build_observation(
        self,
        front_distance: int,
        landmarks: dict[str, int] | None,
        side_walls: dict[str, bool] | None,
        collision_feedback: bool,
        current_position: tuple[int, int] | None = None,
        heading: str | None = None,
        include_initial_state: bool = False,
        path_side_walls: list[dict[str, bool]] | None = None,
    ) -> str:
        observation = []
        if include_initial_state and current_position is not None and heading is not None:
            observation.append(
                f"[Init] Current position: ({current_position[0]}, {current_position[1]}); "
                f"heading: {heading}."
            )
        if front_distance == 0:
            observation.append("[Front Wall] You are facing the wall.")
        else:
            observation.append(
                f"[Front Wall] A wall is {front_distance} "
                f"{'step' if front_distance == 1 else 'steps'} away.")
        landmark_names = ["start", "goal"]
        for key in landmark_names:
            if landmarks and key in landmarks:
                landmark_distance = landmarks[key]
                if landmark_distance == 0:
                    observation.append(f"[Landmark] You are at the {key} point.")
                else:
                    observation.append(
                        f"[Landmark] The {key} point is {landmark_distance} "
                        f"{'step' if landmark_distance == 1 else 'steps'} ahead."
                    )
        if side_walls is not None:
            left_state = "Has" if side_walls.get("left", False) else "No"
            right_state = "Has" if side_walls.get("right", False) else "No"
            observation.append(
                "[Sidewalls] Current position — "
                f"{left_state} sidewall on the left; "
                f"{right_state} sidewall on the right."
            )
        for steps, walls in enumerate(path_side_walls or (), start=1):
            left_state = "Has" if walls.get("left", False) else "No"
            right_state = "Has" if walls.get("right", False) else "No"
            observation.append(
                f"[Sidewalls] {steps} {'step' if steps == 1 else 'steps'} ahead — "
                f"{left_state} sidewall on the left; "
                f"{right_state} sidewall on the right."
            )
        if collision_feedback:
            observation.append("[Warning] You hit the wall.")
        observation.append("Choose the next action.")
        return "\n".join(observation)


def _assistant_history_message(result: dict) -> dict:
    """Preserve every supported assistant field for the next chat request."""
    message = result.get("message")
    if isinstance(message, dict):
        history = {
            key: value
            for key, value in message.items()
            if key in {"role", "content", "thinking", "tool_calls", "images"}
        }
        history["role"] = "assistant"
        history.setdefault("content", "")
        return history
    return {
        "role": "assistant",
        "content": str(result.get("response", "")),
        "thinking": str(result.get("thinking", "")),
    }


def _http_error_message(exc: error.HTTPError) -> str:
    """Include Ollama's JSON error detail instead of hiding it behind the status text."""
    try:
        body = exc.read().decode("utf-8", errors="replace")
        detail = json.loads(body).get("error")
    except (AttributeError, json.JSONDecodeError, OSError):
        detail = None
    return f"Ollama request failed (HTTP {exc.code}): {detail or exc.reason}"


def _extract_response_text(result: dict) -> str:
    """Return generated content, including a safe fallback for thinking models."""
    response = result.get("response")
    if isinstance(response, str) and response.strip():
        return response

    message = result.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content

    thinking_values = [result.get("thinking")]
    if isinstance(message, dict):
        thinking_values.append(message.get("thinking"))
    for thinking in thinking_values:
        if not isinstance(thinking, str):
            continue
        candidates = re.findall(r"\{[^{}]*\}", thinking, re.DOTALL)
        for candidate in reversed(candidates):
            if re.search(r"['\"]?action['\"]?\s*:", candidate, re.IGNORECASE):
                return candidate

    raw_output = ""
    for value in (response, *(thinking_values)):
        if isinstance(value, str) and value.strip():
            raw_output = value
            break
    raise InvalidModelOutput("The model returned no content and its thinking contained no executable JSON action", raw_output)


def parse_action(text: str, _front_distance: int | None = None) -> Action:
    """Parse JSON and repair common formatting mistakes made by local models."""
    data = _parse_json_object(text)
    action = str(data.get("action", "")).lower().strip()
    aliases = {"左": "left", "左转": "left", "right": "right", "右": "right", "右转": "right", "直行": "forward", "前进": "forward"}
    action = aliases.get(action, action)
    if action in {"left", "right"}:
        return Action(action)
    if action == "forward":
        return Action(action, 1)
    raise InvalidModelOutput(f"Unknown action: {action!r}", text)


def _parse_json_object(text: str) -> dict:
    candidates = []
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()
    candidates.append(cleaned)
    match = re.search(r"\{.*?\}", cleaned, re.DOTALL)
    if match:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except (json.JSONDecodeError, TypeError):
            pass
        try:
            value = ast.literal_eval(candidate)
            if isinstance(value, dict):
                return value
        except (SyntaxError, ValueError, TypeError):
            pass

        repaired = re.sub(r"([,{]\s*)([A-Za-z_][\w-]*)(\s*:)", r'\1"\2"\3', candidate)
        repaired = re.sub(r",\s*([}])", r"\1", repaired)
        repaired = re.sub(r"(:\s*)(left|right|forward)(\s*[,}])", r'\1"\2"\3', repaired, flags=re.IGNORECASE)
        repaired = repaired.replace("'", '"')
        try:
            value = json.loads(repaired)
            if isinstance(value, dict):
                return value
        except (json.JSONDecodeError, TypeError):
            pass

    raise InvalidModelOutput("The model response is not a repairable JSON action", text)


class RuleNavigator:
    """Offline fallback: keeps moving forward, then turns right at a wall."""

    def decide(self, front_distance: int) -> Action:
        return Action("forward", front_distance) if front_distance else Action("right")
