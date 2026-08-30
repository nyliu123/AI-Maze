from __future__ import annotations

from io import BytesIO
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from maze_ollama.agent import (
    InvalidModelOutput,
    OllamaNavigator,
    _extract_response_text,
    parse_action,
)


class _Response:
    def __init__(self, payload: dict):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        return False

    def read(self):
        return self.payload


class AgentResponseTests(unittest.TestCase):
    def test_extracts_normal_response(self):
        self.assertEqual(_extract_response_text({"response": '{"action":"left"}'}), '{"action":"left"}')

    def test_recovers_last_action_from_thinking_when_response_is_empty(self):
        result = {
            "response": "",
            "thinking": '先考虑 {"action":"left"}，最终选择 {"action":"forward"}',
        }
        self.assertEqual(_extract_response_text(result), '{"action":"forward"}')

    def test_empty_response_raises_invalid_model_output(self):
        with self.assertRaisesRegex(InvalidModelOutput, "model returned no content"):
            _extract_response_text({"response": "", "thinking": "没有给出动作"})

    def test_repairs_common_json_format_error(self):
        self.assertEqual(parse_action("{action: forward,}", 2).kind, "forward")

    def test_decide_sends_schema_and_system_feedback(self):
        captured = {}

        def urlopen(req, timeout):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            return _Response(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "thinking": '最终动作是 {"action":"right"}',
                    }
                }
            )

        navigator = OllamaNavigator("test-model", num_ctx=16384)
        with patch("maze_ollama.agent.request.urlopen", side_effect=urlopen):
            action = navigator.decide(0, model_feedback="上一条 JSON 无法解析")

        self.assertEqual(action.kind, "right")
        self.assertTrue(captured["url"].endswith("/api/chat"))
        self.assertEqual(captured["body"]["format"], OllamaNavigator.ACTION_SCHEMA)
        self.assertTrue(captured["body"]["stream"])
        self.assertTrue(captured["body"]["shift"])
        self.assertEqual(captured["body"]["options"]["num_ctx"], 16384)
        self.assertEqual(captured["body"]["options"]["num_keep"], 512)
        self.assertEqual(captured["body"]["options"]["num_predict"], -1)
        self.assertEqual(
            [message["role"] for message in captured["body"]["messages"]],
            ["system", "system", "user"],
        )
        self.assertIn("上一条 JSON 无法解析", captured["body"]["messages"][1]["content"])
        self.assertEqual(
            [message["role"] for message in navigator.messages],
            ["system", "system", "user", "assistant"],
        )
        self.assertIn("thinking", navigator.messages[-1])

    def test_decide_reports_ollama_http_error_detail(self):
        response = BytesIO(b'{"error":"failed to allocate buffer for kv cache"}')
        failure = HTTPError(
            "http://localhost:11434/api/chat",
            500,
            "Internal Server Error",
            {},
            response,
        )

        navigator = OllamaNavigator("test-model")
        with patch("maze_ollama.agent.request.urlopen", side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, "failed to allocate buffer for kv cache"):
                navigator.decide(0)

    def test_each_request_resends_complete_chat_history(self):
        request_bodies = []
        responses = iter(
            [
                {"message": {"role": "assistant", "content": '{"action":"left"}'}},
                {"message": {"role": "assistant", "content": '{"action":"forward"}'}},
            ]
        )

        def urlopen(req, timeout):
            request_bodies.append(json.loads(req.data.decode("utf-8")))
            return _Response(next(responses))

        navigator = OllamaNavigator("test-model")
        with patch("maze_ollama.agent.request.urlopen", side_effect=urlopen):
            navigator.decide(2, current_position=(0, 0), heading="东")
            navigator.decide(1, current_position=(0, 0), heading="北")

        first_history = request_bodies[0]["messages"]
        second_history = request_bodies[1]["messages"]
        self.assertEqual(second_history[: len(first_history)], first_history)
        self.assertEqual(
            [message["role"] for message in second_history],
            ["system", "user", "assistant", "user"],
        )
        self.assertIn("[Init] Current position", first_history[1]["content"])
        self.assertNotIn("[Init] Current position", second_history[-1]["content"])

    def test_invalid_output_remains_in_history_before_system_correction(self):
        request_bodies = []
        responses = iter(
            [
                {"message": {"role": "assistant", "content": "not valid json"}},
                {"message": {"role": "assistant", "content": '{"action":"right"}'}},
            ]
        )

        def urlopen(req, timeout):
            request_bodies.append(json.loads(req.data.decode("utf-8")))
            return _Response(next(responses))

        navigator = OllamaNavigator("test-model")
        with patch("maze_ollama.agent.request.urlopen", side_effect=urlopen):
            with self.assertRaises(InvalidModelOutput):
                navigator.decide(0)
            navigator.decide(0, model_feedback="上一条回复无法解析")

        second_history = request_bodies[1]["messages"]
        self.assertEqual(
            [message["role"] for message in second_history],
            ["system", "user", "assistant", "system", "user"],
        )
        self.assertEqual(second_history[2]["content"], "not valid json")
        self.assertIn("上一条回复无法解析", second_history[3]["content"])

    def test_stop_generation_closes_stream_and_posts_model_stop_signal(self):
        captured = {}

        class _ActiveResponse:
            closed = False

            def close(self):
                self.closed = True

        active_response = _ActiveResponse()
        navigator = OllamaNavigator("test-model", host="http://example.test")
        navigator._active_response = active_response

        def urlopen(req, timeout):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _Response({})

        with patch("maze_ollama.agent.request.urlopen", side_effect=urlopen):
            navigator.stop_generation()

        self.assertTrue(active_response.closed)
        self.assertEqual(captured["url"], "http://example.test/api/generate")
        self.assertEqual(
            captured["body"],
            {"model": "test-model", "keep_alive": 0, "stream": False},
        )

    def test_prompt_describes_peripheral_walls_for_each_visible_forward_cell(self):
        navigator = OllamaNavigator("test-model")

        prompt = navigator.build_prompt(
            2,
            side_walls={"left": True, "right": False},
            path_side_walls=[
                {"left": False, "right": True},
                {"left": True, "right": True},
            ],
        )

        self.assertIn("[Sidewalls] 1 step ahead — No sidewall on the left; Has sidewall on the right", prompt)
        self.assertIn("[Sidewalls] 2 steps ahead — Has sidewall on the left; Has sidewall on the right", prompt)


if __name__ == "__main__":
    unittest.main()
