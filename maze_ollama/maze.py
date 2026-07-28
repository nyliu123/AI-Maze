from __future__ import annotations

from dataclasses import dataclass
import random


NORTH, EAST, SOUTH, WEST = range(4)
DELTAS = ((0, -1), (1, 0), (0, 1), (-1, 0))
DIR_NAMES = ("north", "east", "south", "west")


@dataclass
class Cell:
    walls: set[int]


class Maze:
    """A rectangular perfect maze generated with randomized DFS."""

    def __init__(self, width: int, height: int, seed: int | None = None):
        if width < 2 or height < 2:
            raise ValueError("Maze width and height must both be at least 2")
        self.width = width
        self.height = height
        self.cells = [Cell({NORTH, EAST, SOUTH, WEST}) for _ in range(width * height)]
        self.random = random.Random(seed)
        self._generate()

    def _index(self, x: int, y: int) -> int:
        return y * self.width + x

    def _generate(self) -> None:
        visited = {(0, 0)}
        stack = [(0, 0)]
        while stack:
            x, y = stack[-1]
            choices = []
            for direction, (dx, dy) in enumerate(DELTAS):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in visited:
                    choices.append((direction, nx, ny))
            if not choices:
                stack.pop()
                continue
            direction, nx, ny = self.random.choice(choices)
            opposite = (direction + 2) % 4
            self.cells[self._index(x, y)].walls.remove(direction)
            self.cells[self._index(nx, ny)].walls.remove(opposite)
            visited.add((nx, ny))
            stack.append((nx, ny))

    def has_wall(self, x: int, y: int, direction: int) -> bool:
        return direction in self.cells[self._index(x, y)].walls

    def distance_to_wall(self, x: int, y: int, direction: int) -> int:
        """Return the number of cells that can be traversed before the wall."""
        distance = 0
        while not self.has_wall(x, y, direction):
            dx, dy = DELTAS[direction]
            x, y = x + dx, y + dy
            distance += 1
        return distance

    def distance_to_target_ahead(self, x: int, y: int, direction: int, target: tuple[int, int]) -> int | None:
        """Return target distance when it is visible straight ahead before the next wall."""
        for distance in range(self.distance_to_wall(x, y, direction) + 1):
            if (x, y) == target:
                return distance
            dx, dy = DELTAS[direction]
            x, y = x + dx, y + dy
        return None

    def render(self, agent: tuple[int, int] | None = None, goal: tuple[int, int] | None = None) -> str:
        lines = ["+" + "---+" * self.width]
        for y in range(self.height):
            middle = ""
            bottom = "+"
            for x in range(self.width):
                marker = " "
                if agent == (x, y):
                    marker = "A"
                elif goal == (x, y):
                    marker = "G"
                middle += ("|" if self.has_wall(x, y, WEST) else " ") + f" {marker} "
                bottom += ("---" if self.has_wall(x, y, SOUTH) else "   ") + "+"
            lines.append(middle + ("|" if self.has_wall(self.width - 1, y, EAST) else " "))
            lines.append(bottom)
        return "\n".join(lines)
