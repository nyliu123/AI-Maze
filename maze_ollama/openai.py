from __future__ import annotations

import json
from collections.abc import Callable
from urllib import request

from maze_ollama.agent import (
    Action,
    GenerationCancelled,
    OllamaNavigator,
    parse_action,
)


class OpenAINavigator(OllamaNavigator):
    """Maze navigator backed by an OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30,
    ):
        super().__init__(model=model, host=base_url, timeout=timeout)
        self.api_key = api_key
        self.url = base_url.rstrip("/") + "/chat/completions"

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
            raise RuntimeError("OpenAI api_key is empty; set online_model.api_key in settings.json")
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
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "maze_action",
                    "strict": True,
                    "schema": self.ACTION_SCHEMA,
                },
            },
        }
        req = request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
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
        message = result.get("choices", [{}])[0].get("message", {})
        content = message.get("content", "")
        self.messages.extend(new_messages)
        self.messages.append({"role": "assistant", "content": content})
        return parse_action(content)

    def stop_generation(self) -> None:
        self._cancel_event.set()
        with self._response_lock:
            response = self._active_response
        if response is not None:
            try:
                response.close()
            except (OSError, ValueError):
                pass
