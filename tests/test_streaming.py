from __future__ import annotations

from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

from maze_ollama.streaming import ThinkingTimedOut, read_chat_stream


class _Socket:
    def __init__(self):
        self.timeouts = []

    def settimeout(self, timeout):
        self.timeouts.append(timeout)


class _Stream:
    def __init__(self, events: list[dict]):
        self.lines = [(json.dumps(event) + "\n").encode("utf-8") for event in events]
        self.socket = _Socket()
        self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=self.socket))

    def __iter__(self):
        return iter(self.lines)


class ChatStreamTests(unittest.TestCase):
    def test_combines_thinking_and_content_chunks(self):
        stream = _Stream(
            [
                {"message": {"role": "assistant", "thinking": "先看"}},
                {"message": {"role": "assistant", "thinking": "左侧"}},
                {"message": {"role": "assistant", "content": '{"action":"left"}'}, "done": True},
            ]
        )
        progress = []

        result = read_chat_stream(stream, lambda kind, text: progress.append((kind, text)))

        self.assertEqual(result["message"]["thinking"], "先看左侧")
        self.assertEqual(result["message"]["content"], '{"action":"left"}')
        self.assertEqual(
            progress,
            [
                ("thinking", "先看"),
                ("thinking", "左侧"),
                ("content", '{"action":"left"}'),
            ],
        )
        self.assertIn(None, stream.socket.timeouts)

    def test_empty_metadata_does_not_disable_initial_timeout(self):
        stream = _Stream([{"message": {"role": "assistant", "content": ""}, "done": True}])

        read_chat_stream(stream)

        self.assertEqual(stream.socket.timeouts, [])

    def test_thinking_stops_at_time_limit(self):
        stream = _Stream([{"message": {"role": "assistant", "thinking": "still thinking"}}])

        with self.assertRaisesRegex(ThinkingTimedOut, "10 minutes"):
            with patch("maze_ollama.streaming.time.monotonic", side_effect=[0, 601]):
                read_chat_stream(stream, thinking_timeout=600)

    def test_answer_content_ends_thinking_time_limit(self):
        stream = _Stream(
            [{"message": {"role": "assistant", "content": '{"action":"left"}'}, "done": True}]
        )

        with patch("maze_ollama.streaming.time.monotonic", return_value=601):
            result = read_chat_stream(stream, thinking_timeout=600)

        self.assertEqual(result["message"]["content"], '{"action":"left"}')
        self.assertIn(None, stream.socket.timeouts)


if __name__ == "__main__":
    unittest.main()
