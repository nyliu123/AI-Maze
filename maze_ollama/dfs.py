from __future__ import annotations

from maze_ollama.agent import Action
from maze_ollama.maze import DELTAS, DIR_NAMES, Maze


class SimpleDFSNavigator:
    """Deterministic depth-first maze solver with the navigator interface."""

    def __init__(self, maze: Maze, start: tuple[int, int], goal: tuple[int, int]):
        self.maze = maze
        self.goal = goal
        self.next_direction = self._solve(start)

    def _solve(self, start: tuple[int, int]) -> dict[tuple[int, int], int]:
        visited = {start}
        path: list[tuple[tuple[int, int], int]] = []

        def visit(position: tuple[int, int]) -> bool:
            if position == self.goal:
                return True
            x, y = position
            for direction, (dx, dy) in enumerate(DELTAS):
                next_position = x + dx, y + dy
                if self.maze.has_wall(x, y, direction) or next_position in visited:
                    continue
                visited.add(next_position)
                path.append((position, direction))
                if visit(next_position):
                    return True
                path.pop()
            return False

        if not visit(start):
            raise RuntimeError("DFS could not find a route to the maze goal")
        return dict(path)

    def build_prompt(
        self,
        _front_distance: int,
        _landmarks=None,
        _side_walls=None,
        _collision_feedback=False,
        current_position: tuple[int, int] | None = None,
        heading: str | None = None,
        _model_feedback=None,
        _path_side_walls=None,
    ) -> str:
        return f"[DFS] Current position: {current_position}; heading: {heading}. Choose the next action."

    def decide(
        self,
        _front_distance: int,
        _landmarks=None,
        _side_walls=None,
        _collision_feedback=False,
        current_position: tuple[int, int] | None = None,
        heading: str | None = None,
        _model_feedback=None,
        on_progress=None,
        _path_side_walls=None,
        **_kwargs,
    ) -> Action:
        if current_position is None or heading not in DIR_NAMES:
            raise ValueError("DFS requires the current position and heading")
        target_direction = self.next_direction[current_position]
        current_direction = DIR_NAMES.index(heading)
        difference = (target_direction - current_direction) % 4
        if difference == 0:
            return Action("forward")
        return Action("right" if difference == 1 else "left")

    def prepare_generation(self) -> None:
        pass

    def stop_generation(self) -> None:
        pass
