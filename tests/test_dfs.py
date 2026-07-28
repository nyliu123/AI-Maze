from __future__ import annotations

import unittest

from maze_ollama.dfs import SimpleDFSNavigator
from maze_ollama.maze import DIR_NAMES, EAST, Maze


class SimpleDFSNavigatorTests(unittest.TestCase):
    def test_follows_a_route_to_the_goal(self):
        maze = Maze(4, 4, seed=7)
        navigator = SimpleDFSNavigator(maze, (0, 0), (3, 3))
        position = [0, 0]
        direction = EAST

        for _ in range(100):
            if tuple(position) == (3, 3):
                break
            action = navigator.decide(
                maze.distance_to_wall(*position, direction),
                current_position=tuple(position),
                heading=DIR_NAMES[direction],
            )
            if action.kind == "left":
                direction = (direction - 1) % 4
            elif action.kind == "right":
                direction = (direction + 1) % 4
            else:
                self.assertFalse(maze.has_wall(*position, direction))
                dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[direction]
                position[0] += dx
                position[1] += dy

        self.assertEqual(tuple(position), (3, 3))
