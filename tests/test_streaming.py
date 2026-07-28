from __future__ import annotations

from types import SimpleNamespace
import json
import unittest

from maze_ollama.streaming import read_chat_stream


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


if __name__ == "__main__":
    unittest.main()
