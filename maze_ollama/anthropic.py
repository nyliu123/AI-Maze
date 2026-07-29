from __future__ import annotations

import json
from collections.abc import Callable
from urllib import request

from maze_ollama.agent import (
    Action,
    GenerationCancelled,
    InvalidModelOutput,
    OllamaNavigator,
    parse_action,
)


class AnthropicNavigator(OllamaNavigator):
    """Maze navigator backed by Anthropic's Messages API."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        timeout: float = 30,
    ):
        super().__init__(model=model, host=base_url, timeout=timeout)
        self.api_key = api_key
        self.url = base_url.rstrip("/") + "/messages"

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
        if not self.api_key:
            raise RuntimeError("Anthropic api_key is empty; set online_model.api_key in settings.json")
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
        if model_feedback:
            observation = f"[Correction] {model_feedback}\n{observation}"
        new_message = {"role": "user", "content": observation}
        body = {
            "model": self.model,
            "max_tokens": 256,
            "system": self.SYSTEM_PROMPT,
            "messages": [*self.messages, new_message],
            "tools": [
                {
                    "name": "maze_action",
                    "description": "Choose the player's next maze action.",
                    "input_schema": self.ACTION_SCHEMA,
                }
            ],
            "tool_choice": {"type": "tool", "name": "maze_action"},
        }
        req = request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        with request.urlopen(req, timeout=self.timeout) as response:
            with self._response_lock:
                self._active_response = response
            try:
                if self._cancel_event.is_set():
                    raise GenerationCancelled("Model generation was stopped")
                result = json.loads(response.read().decode("utf-8"))
                if self._cancel_event.is_set():
                    raise GenerationCancelled("Model generation was stopped")
            finally:
                with self._response_lock:
                    if self._active_response is response:
                        self._active_response = None

        action_data = self._extract_action(result)
        action_text = json.dumps(action_data)
        self.messages.append(new_message)
        self.messages.append({"role": "assistant", "content": action_text})
        return parse_action(action_text)

    @staticmethod
    def _extract_action(result: dict) -> dict:
        content = result.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") == "maze_action":
                    tool_input = block.get("input")
                    if isinstance(tool_input, dict):
                        return tool_input
            text = "".join(
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
            if text.strip():
                action = parse_action(text)
                return {"action": action.kind}
        raise InvalidModelOutput("Anthropic returned no maze_action tool call", json.dumps(result))

    def stop_generation(self) -> None:
        self._cancel_event.set()
        with self._response_lock:
            response = self._active_response
        if response is not None:
            try:
                response.close()
            except (OSError, ValueError):
                pass
