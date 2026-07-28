from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from maze_ollama.openai import OpenAINavigator


class _Response:
    def __init__(self, payload: dict):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        return False

    def read(self):
        return self.payload


class OpenAINavigatorTests(unittest.TestCase):
    def test_sends_chat_completion_with_json_schema(self):
        captured = {}

        def urlopen(req, timeout):
            captured["url"] = req.full_url
            captured["authorization"] = req.headers["Authorization"]
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _Response({"choices": [{"message": {"content": '{"action":"left"}'}}]})

        navigator = OpenAINavigator("test-model", "secret", "https://example.test/v1")
        with patch("maze_ollama.openai.request.urlopen", side_effect=urlopen):
            action = navigator.decide(0)

        self.assertEqual(action.kind, "left")
        self.assertEqual(captured["url"], "https://example.test/v1/chat/completions")
        self.assertEqual(captured["authorization"], "Bearer secret")
        self.assertEqual(captured["body"]["response_format"]["type"], "json_schema")

    def test_empty_api_key_fails_before_request(self):
        navigator = OpenAINavigator("test-model", "")
        with self.assertRaisesRegex(RuntimeError, "api_key is empty"):
            navigator.decide(0)
