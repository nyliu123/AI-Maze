from __future__ import annotations

from types import SimpleNamespace
import unittest

from maze_ollama.conversation import ConversationView, _ThinkingBlock, _format_elapsed


class _Canvas:
    def __init__(self):
        self.scrolls = []
        self.moves = []
        self.view = (0.0, 1.0)

    def yview_scroll(self, units, mode):
        self.scrolls.append((units, mode))

    def yview(self, *args):
        if args:
            self.moves.append(args)
        return self.view

    def yview_moveto(self, fraction):
        self.moves.append(("moveto", fraction))


class _View:
    canvas = _Canvas()

    @staticmethod
    def winfo_rootx():
        return 100

    @staticmethod
    def winfo_rooty():
        return 200

    @staticmethod
    def winfo_width():
        return 300

    @staticmethod
    def winfo_height():
        return 400

    @staticmethod
    def update_idletasks():
        pass

    @staticmethod
    def _update_scroll_region():
        pass


class MouseWheelTests(unittest.TestCase):
    def setUp(self):
        self.view = _View()
        self.view.canvas = _Canvas()
        self.view._follow_latest = True

    def test_scrolls_when_pointer_is_inside_conversation(self):
        event = SimpleNamespace(x_root=150, y_root=250, delta=120)
        result = ConversationView._on_mousewheel(self.view, event)
        self.assertEqual(result, "break")
        self.assertEqual(self.view.canvas.scrolls, [(-3, "units")])

    def test_ignores_native_popup_outside_conversation(self):
        event = SimpleNamespace(x_root=450, y_root=250, delta=-120)
        result = ConversationView._on_mousewheel(self.view, event)
        self.assertIsNone(result)
        self.assertEqual(self.view.canvas.scrolls, [])

    def test_supports_high_resolution_wheel_delta(self):
        event = SimpleNamespace(x_root=150, y_root=250, delta=-1)
        ConversationView._on_mousewheel(self.view, event)
        self.assertEqual(self.view.canvas.scrolls, [(3, "units")])

    def test_user_scroll_away_disables_auto_follow(self):
        self.view.canvas.view = (0.0, 0.75)
        event = SimpleNamespace(x_root=150, y_root=250, delta=120)

        ConversationView._on_mousewheel(self.view, event)

        self.assertFalse(self.view._follow_latest)

    def test_scrollbar_drag_controls_auto_follow(self):
        self.view.canvas.view = (0.2, 0.8)
        ConversationView._on_scrollbar(self.view, "moveto", "0.2")
        self.assertFalse(self.view._follow_latest)

        self.view.canvas.view = (0.6, 1.0)
        ConversationView._on_scrollbar(self.view, "moveto", "1.0")
        self.assertTrue(self.view._follow_latest)

    def test_auto_follow_only_moves_when_user_is_at_bottom(self):
        self.view._follow_latest = False
        ConversationView._scroll_to_bottom(self.view)
        self.assertEqual(self.view.canvas.moves, [])

        self.view._follow_latest = True
        ConversationView._scroll_to_bottom(self.view)
        self.assertEqual(self.view.canvas.moves, [("moveto", 1.0)])


class ThinkingDurationTests(unittest.TestCase):
    def test_omits_zero_minutes(self):
        self.assertEqual(_format_elapsed(9), "9s")

    def test_includes_nonzero_minutes(self):
        self.assertEqual(_format_elapsed(62), "1 min 2s")


class ThinkingScrollTests(unittest.TestCase):
    def test_scroll_is_locked_to_latest_while_generating(self):
        text = SimpleNamespace(scrolls=[], yview_scroll=lambda *args: text.scrolls.append(args))
        block = SimpleNamespace(finished_elapsed=None, text=text)

        result = _ThinkingBlock._on_mousewheel(block, SimpleNamespace(delta=120))

        self.assertEqual(result, "break")
        self.assertEqual(text.scrolls, [])

    def test_user_can_scroll_after_generation_finishes(self):
        text = SimpleNamespace(scrolls=[], yview_scroll=lambda *args: text.scrolls.append(args))
        block = SimpleNamespace(finished_elapsed=10, text=text)

        result = _ThinkingBlock._on_mousewheel(block, SimpleNamespace(delta=-120))

        self.assertEqual(result, "break")
        self.assertEqual(text.scrolls, [(1, "units")])


if __name__ == "__main__":
    unittest.main()
