from __future__ import annotations

from types import SimpleNamespace
import unittest

from maze_ollama.gui import MazeApp
from maze_ollama.maze import DELTAS, EAST, Maze


class ModelChangeTests(unittest.TestCase):
    def test_idle_model_change_resets_maze(self):
        selected_model = SimpleNamespace(get=lambda: "new-model")
        conversation = SimpleNamespace(names=[], set_ai_name=lambda name: conversation.names.append(name))
        app = SimpleNamespace(
            goal=(7, 7),
            _current_position=lambda: (0, 0),
            running=False,
            pending=False,
            stopping=False,
            animating=False,
            selected_model=selected_model,
            _controller_name=lambda: "new-model",
            conversation=conversation,
            reset_calls=0,
        )
        app.reset = lambda: setattr(app, "reset_calls", app.reset_calls + 1)

        MazeApp.change_model(app)

        self.assertEqual(conversation.names, ["new-model"])
        self.assertEqual(app.reset_calls, 1)

    def test_model_change_at_goal_resets_even_during_final_animation(self):
        conversation = SimpleNamespace(names=[], set_ai_name=lambda name: conversation.names.append(name))
        app = SimpleNamespace(
            goal=(7, 7),
            _current_position=lambda: (7, 7),
            running=False,
            pending=False,
            stopping=False,
            animating=True,
            _controller_name=lambda: "new-model",
            conversation=conversation,
            reset_calls=0,
        )
        app.reset = lambda: setattr(app, "reset_calls", app.reset_calls + 1)

        MazeApp.change_model(app)

        self.assertEqual(conversation.names, ["new-model"])
        self.assertEqual(app.reset_calls, 1)

    def test_controller_name_omits_type_suffix(self):
        for displayed, expected in (
            ("llama3.2 (local)", "llama3.2"),
            ("gpt-test (online)", "gpt-test"),
            ("Simple DFS (policy)", "Simple DFS"),
        ):
            with self.subTest(displayed=displayed):
                app = SimpleNamespace(selected_model=SimpleNamespace(get=lambda: displayed))
                self.assertEqual(MazeApp._controller_name(app), expected)

    def test_display_suffix_is_not_part_of_ollama_model_name(self):
        app = MazeApp.__new__(MazeApp)
        app.selected_model = SimpleNamespace(get=lambda: "llama3.2 (local)")
        app.args = SimpleNamespace(host="http://localhost:11434", context_size=4096)

        navigator = app._new_navigator()

        self.assertEqual(navigator.model, "llama3.2")

    def test_display_suffix_is_not_part_of_openai_model_name(self):
        app = MazeApp.__new__(MazeApp)
        app.selected_model = SimpleNamespace(get=lambda: "gpt-test (online)")
        app.args = SimpleNamespace(
            model_provider="openai",
            api_key="secret",
            base_url="https://example.test/v1",
        )

        navigator = app._new_navigator()

        self.assertEqual(navigator.model, "gpt-test")

    def test_online_model_uses_anthropic_provider(self):
        app = MazeApp.__new__(MazeApp)
        app.selected_model = SimpleNamespace(get=lambda: "claude-test (online)")
        app.args = SimpleNamespace(
            model_provider="anthropic",
            api_key="secret",
            base_url="https://example.test/v1",
        )

        navigator = app._new_navigator()

        self.assertEqual(navigator.model, "claude-test")

    def test_unknown_model_provider_is_rejected(self):
        app = MazeApp.__new__(MazeApp)
        app.selected_model = SimpleNamespace(get=lambda: "test-model (online)")
        app.args = SimpleNamespace(
            model_provider="unknown",
            api_key="secret",
            base_url="https://example.test/v1",
        )

        with self.assertRaisesRegex(ValueError, "Unknown model provider"):
            app._new_navigator()

    def test_controller_without_type_suffix_is_rejected(self):
        app = MazeApp.__new__(MazeApp)
        app.selected_model = SimpleNamespace(get=lambda: "gpt-test")

        with self.assertRaisesRegex(ValueError, "Unknown navigator type"):
            app._new_navigator()


class PauseResumeTests(unittest.TestCase):
    def test_resume_reuses_the_last_system_message(self):
        app = SimpleNamespace(reuse_last_prompt=True, prompts=[], _conversation_enabled=lambda: True)
        app._append_user_message = lambda prompt: app.prompts.append(prompt)

        MazeApp._show_request_prompt(app, "same observation")

        self.assertEqual(app.prompts, [])
        self.assertFalse(app.reuse_last_prompt)

        MazeApp._show_request_prompt(app, "next observation")
        self.assertEqual(app.prompts, ["next observation"])

    def test_dfs_does_not_append_conversation_prompt(self):
        app = SimpleNamespace(reuse_last_prompt=False, prompts=[], _conversation_enabled=lambda: False)
        app._append_user_message = lambda prompt: app.prompts.append(prompt)

        MazeApp._show_request_prompt(app, "DFS observation")

        self.assertEqual(app.prompts, [])


class _Control:
    def __init__(self):
        self.options = {}
        self.manager = "pack"

    def configure(self, **options):
        self.options.update(options)

    def pack(self, **_options):
        self.manager = "pack"

    def pack_forget(self):
        self.manager = ""

    def winfo_manager(self):
        return self.manager


class FinishedControlTests(unittest.TestCase):
    def test_model_selector_and_reset_remain_enabled_at_goal(self):
        controls = [_Control() for _ in range(3)]
        app = SimpleNamespace(
            manual_mode=SimpleNamespace(get=lambda: False),
            goal=(7, 7),
            _current_position=lambda: (7, 7),
            running=False,
            paused=False,
            pending=False,
            stopping=False,
            animating=True,
            draw_mode_switch=lambda: None,
            mode_switch=_Control(),
            model_box=_Control(),
            start_button=_Control(),
            step_button=_Control(),
            reset_button=_Control(),
            manual_buttons=controls,
            model_section=_Control(),
            auto_buttons=_Control(),
            conversation=_Control(),
            manual_buttons_frame=_Control(),
            info_label=_Control(),
            _conversation_enabled=lambda: True,
        )

        MazeApp.update_control_states(app)

        self.assertEqual(app.mode_switch.options["state"], "disabled")
        self.assertEqual(app.model_box.options["state"], "readonly")
        self.assertEqual(app.start_button.options["state"], "disabled")
        self.assertEqual(app.step_button.options["state"], "disabled")
        self.assertEqual(app.reset_button.options["state"], "normal")
        self.assertTrue(all(control.options["state"] == "disabled" for control in controls))


class ForwardObservationTests(unittest.TestCase):
    def test_observes_each_reachable_cell_before_front_wall(self):
        app = MazeApp.__new__(MazeApp)
        app.maze = Maze(5, 5, seed=7)
        app.position = [0, 0]
        app.direction = EAST
        front_distance = app.maze.distance_to_wall(0, 0, EAST)

        observations = app.forward_peripheral_walls(front_distance)

        self.assertEqual(len(observations), front_distance)
        x, y = app.position
        dx, dy = DELTAS[EAST]
        for steps, walls in enumerate(observations, start=1):
            x, y = x + dx, y + dy
            self.assertEqual(walls["left"], app.maze.has_wall(x, y, (EAST - 1) % 4))
            self.assertEqual(walls["right"], app.maze.has_wall(x, y, (EAST + 1) % 4))


if __name__ == "__main__":
    unittest.main()
