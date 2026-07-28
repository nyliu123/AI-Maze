from __future__ import annotations

import math


FOV = math.radians(70)


def direction_angle(direction: int) -> float:
    """Convert maze direction (N/E/S/W) to a world-space camera angle."""
    return (direction - 1) * math.pi / 2


def render_first_person(canvas, maze, position, camera_angle: float, width: int, height: int, start, goal) -> None:
    """Render a ray-cast first-person view of the maze on a Tk canvas."""
    horizon = height * .48
    canvas.create_rectangle(0, 0, width, horizon, fill="#756957", outline="")
    canvas.create_rectangle(0, horizon, width, height, fill="#4a3032", outline="")
    for band in range(8):
        y0 = horizon + (height - horizon) * band / 8
        y1 = horizon + (height - horizon) * (band + 1) / 8
        red = 76 - band * 3
        green = 48 - band * 2
        blue = 50 - band * 2
        canvas.create_rectangle(0, y0, width, y1, fill=f"#{red:02x}{green:02x}{blue:02x}", outline="")

    px, py = position[0] + .5, position[1] + .5
    ray_count = max(80, min(220, width // 2))
    strip_width = width / ray_count
    projection = (height * .56) / math.tan(FOV / 2)
    top_edge = []
    bottom_edge = []
    corner_edges = []
    previous_top = previous_bottom = None
    previous_plane = None

    for index in range(ray_count):
        screen_ratio = (index + .5) / ray_count - .5
        ray_angle = camera_angle + screen_ratio * FOV
        raw_distance, side, plane = _cast_ray(maze, px, py, ray_angle)
        distance = max(.04, raw_distance * math.cos(ray_angle - camera_angle))
        wall_height = min(height * 2.5, projection / distance)
        top = horizon - wall_height / 2
        bottom = horizon + wall_height / 2
        brightness = max(.28, min(1.0, 1.08 / (1 + distance * .16)))
        if side == "horizontal":
            brightness *= .82
        color = _shade((181, 153, 119), brightness)
        x0 = index * strip_width
        canvas.create_rectangle(x0, top, x0 + strip_width + 1, bottom, fill=color, outline="")
        edge_x = x0 + strip_width / 2
        top_edge.extend((edge_x, top))
        bottom_edge.extend((edge_x, bottom))
        if previous_top is not None and (plane != previous_plane or abs(top - previous_top) > height * .12):
            corner_edges.append((x0, min(top, previous_top), x0, max(bottom, previous_bottom)))
        previous_top, previous_bottom, previous_plane = top, bottom, plane

    if len(top_edge) >= 4:
        canvas.create_line(*top_edge, fill="#17100c", width=1)
        canvas.create_line(*bottom_edge, fill="#17100c", width=1)
    for edge in corner_edges:
        canvas.create_line(*edge, fill="#17100c", width=1)
    canvas.create_rectangle(1, 1, width - 1, height - 1, outline="#17100c", width=1)

    for target, label, color in ((start, "S", "#2f8f4e"), (goal, "E", "#c43d3d")):
        _draw_marker(canvas, maze, px, py, camera_angle, width, height, horizon, projection, target, label, color)


def _cast_ray(maze, px: float, py: float, angle: float) -> tuple[float, str, tuple[str, int]]:
    dx, dy = math.cos(angle), math.sin(angle)
    cell_x, cell_y = int(px), int(py)
    delta_x = abs(1 / dx) if abs(dx) > 1e-9 else float("inf")
    delta_y = abs(1 / dy) if abs(dy) > 1e-9 else float("inf")
    step_x = 1 if dx >= 0 else -1
    step_y = 1 if dy >= 0 else -1
    side_x = ((cell_x + 1 - px) if step_x > 0 else (px - cell_x)) * delta_x
    side_y = ((cell_y + 1 - py) if step_y > 0 else (py - cell_y)) * delta_y

    for _ in range((maze.width + maze.height) * 3):
        if side_x < side_y:
            distance = side_x
            wall_direction = 1 if step_x > 0 else 3
            if maze.has_wall(cell_x, cell_y, wall_direction):
                boundary_x = cell_x + 1 if step_x > 0 else cell_x
                return distance, "vertical", ("vertical", boundary_x)
            cell_x += step_x
            side_x += delta_x
        else:
            distance = side_y
            wall_direction = 2 if step_y > 0 else 0
            if maze.has_wall(cell_x, cell_y, wall_direction):
                boundary_y = cell_y + 1 if step_y > 0 else cell_y
                return distance, "horizontal", ("horizontal", boundary_y)
            cell_y += step_y
            side_y += delta_y
        if not (0 <= cell_x < maze.width and 0 <= cell_y < maze.height):
            return distance, "vertical", ("outside", 0)
    return maze.width + maze.height, "vertical", ("outside", 0)


def _draw_marker(canvas, maze, px, py, camera_angle, width, height, horizon, projection, target, label, color):
    tx, ty = target[0] + .5, target[1] + .5
    dx, dy = tx - px, ty - py
    distance = math.hypot(dx, dy)
    if distance < .05:
        return
    target_angle = math.atan2(dy, dx)
    relative = _normalize_angle(target_angle - camera_angle)
    if abs(relative) > FOV * .52:
        return
    wall_distance, _, _ = _cast_ray(maze, px, py, target_angle)
    if wall_distance < distance - .3:
        return
    depth = distance * math.cos(relative)
    if depth <= .05:
        return
    screen_x = width / 2 + math.tan(relative) * (width / 2) / math.tan(FOV / 2)
    screen_y = horizon + projection * .34 / depth
    radius = max(6, min(28, 24 / depth))
    pole_top = screen_y - radius * 1.8
    pole_bottom = screen_y + radius * .65
    if pole_top >= height:
        return
    canvas.create_line(screen_x, pole_top, screen_x, pole_bottom, fill="#17100c", width=max(1, int(radius * .14)))
    canvas.create_polygon(
        screen_x,
        pole_top,
        screen_x + radius * 1.8,
        pole_top + radius * .35,
        screen_x,
        pole_top + radius * 1.05,
        fill=color,
        outline="#17100c",
        width=1,
    )
    canvas.create_text(screen_x + radius * .52, pole_top + radius * .48, text=label, fill="#fff8eb", font=("Segoe UI", max(4, int(radius * .48)), "bold"))


def _normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _shade(color: tuple[int, int, int], factor: float) -> str:
    red, green, blue = (max(0, min(255, int(channel * factor))) for channel in color)
    return f"#{red:02x}{green:02x}{blue:02x}"
