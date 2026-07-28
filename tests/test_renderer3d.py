from __future__ import annotations

import math
import unittest

from maze_ollama.renderer3d import _draw_marker


class _OpenMaze:
    width = 3
    height = 3

    @staticmethod
    def has_wall(_x, _y, _direction):
        return False


class _Canvas:
    def __init__(self):
        self.items = []

    def create_line(self, *args, **kwargs):
        self.items.append(("line", args, kwargs))

    def create_polygon(self, *args, **kwargs):
        self.items.append(("polygon", args, kwargs))

    def create_text(self, *args, **kwargs):
        self.items.append(("text", args, kwargs))


class MarkerProjectionTests(unittest.TestCase):
    def test_marker_is_drawn_while_visible(self):
        canvas = _Canvas()
        _draw_marker(canvas, _OpenMaze(), 1.5, .5, math.pi, 500, 280, 134.4, 224, (0, 0), "S", "#2f8f4e")
        self.assertTrue(any(kind == "text" for kind, _args, _kwargs in canvas.items))

    def test_marker_disappears_after_leaving_bottom_of_view(self):
        canvas = _Canvas()
        _draw_marker(canvas, _OpenMaze(), .8, .5, math.pi, 500, 280, 134.4, 224, (0, 0), "S", "#2f8f4e")
        self.assertEqual(canvas.items, [])


if __name__ == "__main__":
    unittest.main()
