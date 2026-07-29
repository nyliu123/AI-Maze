from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from maze_ollama.anthropic import AnthropicNavigator


class _Response:
    def __init__(self, payload: dict):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        return False

    def read(self):
        return self.payload


class AnthropicNavigatorTests(unittest.TestCase):
    def test_sends_messages_request_with_forced_action_tool(self):
        captured = {}

        def urlopen(req, timeout):
            captured["url"] = req.full_url
            captured["api_key"] = req.get_header("X-api-key")
            captured["version"] = req.get_header("Anthropic-version")
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _Response(
                {
                    "content": [
                        {
                            "type": "tool_use",
                            "name": "maze_action",
                            "input": {"action": "right"},
                        }
                    ]
                }
            )

        navigator = AnthropicNavigator("claude-test", "secret", "https://example.test/v1")
        with patch("maze_ollama.anthropic.request.urlopen", side_effect=urlopen):
            action = navigator.decide(0)

        self.assertEqual(action.kind, "right")
        self.assertEqual(captured["url"], "https://example.test/v1/messages")
        self.assertEqual(captured["api_key"], "secret")
        self.assertEqual(captured["version"], "2023-06-01")
        self.assertEqual(captured["body"]["tool_choice"]["name"], "maze_action")
        self.assertEqual(captured["body"]["tools"][0]["input_schema"], navigator.ACTION_SCHEMA)

    def test_empty_api_key_fails_before_request(self):
        navigator = AnthropicNavigator("claude-test", "")
        with self.assertRaisesRegex(RuntimeError, "api_key is empty"):
            navigator.decide(0)


if __name__ == "__main__":
    unittest.main()
