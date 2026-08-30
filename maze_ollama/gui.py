from __future__ import annotations

import argparse
import math
import queue
import threading
import tkinter as tk
from tkinter import ttk

from maze_ollama.agent import Action, InvalidModelOutput, OllamaNavigator
from maze_ollama.anthropic import AnthropicNavigator
from maze_ollama.conversation import ConversationView
from maze_ollama.dfs import SimpleDFSNavigator
from maze_ollama.maze import DELTAS, DIR_NAMES, EAST, Maze
from maze_ollama.openai import OpenAINavigator
from maze_ollama.renderer3d import direction_angle, render_first_person


LOCAL_SUFFIX = " (local)"
ONLINE_SUFFIX = " (online)"
POLICY_SUFFIX = " (policy)"
DFS_MODEL = "Simple DFS" + POLICY_SUFFIX


class MazeApp:
    """Tkinter visualizer for the maze navigator."""

    def __init__(self, root: tk.Tk, args: argparse.Namespace, models: list[str]):
        self.root = root
        self.args = args
        self.models = models
        self.root.title("AI Maze")
        self.root.minsize(1560, 920)

        self.maze = Maze(args.width, args.height, args.seed)
        self.start = (0, 0)
        self.goal = (args.width - 1, args.height - 1)
        self.position = [0, 0]
        self.direction = EAST
        self.visual_position = (0.0, 0.0)
        self.visual_angle = direction_angle(EAST)
        self.step_count = 0
        self.collision_count = 0
        self.collision_feedback_pending = False
        self.collision_flash = 0.0
        self.running = False
        self.paused = False
        self.pending = False
        self.stopping = False
        self.model_feedback: str | None = None
        self.invalid_output_retries = 0
        self.run_id = 0
        self.animation_id = 0
        self.animating = False
        self.results: queue.Queue[tuple[int, int, Action | None, Exception | None]] = queue.Queue()
        self.progress_results: queue.Queue[tuple[int, str, str]] = queue.Queue()
        self.stop_results: queue.Queue[tuple[int, Exception | None]] = queue.Queue()
        self.thinking_buffer = ""
        self.reuse_last_prompt = False
        self.selected_model = tk.StringVar(value=models[0])
        self.manual_mode = tk.BooleanVar(value=False)
        self.last_manual_mode = False
        self.mode_text = tk.StringVar(value="Auto Mode")
        self.navigator = self._new_navigator()

        view_column = ttk.Frame(root)
        view_column.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(16, 8), pady=16)
        ttk.Label(view_column, text="Bird's-eye View", font=("Segoe UI", 12, "bold")).pack(anchor="center")
        self.canvas = tk.Canvas(view_column, background="#ffffff", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, pady=(6, 12))
        ttk.Label(view_column, text="Player's View", font=("Segoe UI", 12, "bold")).pack(anchor="center")
        self.model_view = tk.Canvas(view_column, height=280, background="#3b2925", highlightthickness=0)
        self.model_view.pack(fill=tk.X, pady=(6, 0))
        self.model_view.bind("<Configure>", lambda _event: self.draw_model_view())

        panel = ttk.Frame(root, padding=(8, 16, 16, 16), width=780)
        panel.pack(side=tk.RIGHT, fill=tk.Y)
        panel.pack_propagate(False)
        ttk.Label(panel, text="AI Maze", font=("Segoe UI", 18, "bold")).pack(anchor="w")

        self.mode_frame = ttk.Frame(panel)
        self.mode_frame.pack(fill=tk.X, pady=(0, 14))
        self.mode_switch = tk.Canvas(
            self.mode_frame,
            width=53,
            height=33,
            background=self.root.cget("background"),
            highlightthickness=0,
        )
        self.mode_switch.pack(side=tk.LEFT)
        self.mode_switch.bind("<Button-1>", self.toggle_mode_switch)
        ttk.Label(self.mode_frame, textvariable=self.mode_text).pack(side=tk.LEFT, padx=(10, 0))

        self.model_section = ttk.Frame(panel)
        self.model_section.pack(fill=tk.X)
        ttk.Label(self.model_section, text="Select a navigator").pack(anchor="w")
        self.model_box = ttk.Combobox(self.model_section, textvariable=self.selected_model, values=models, state="readonly")
        self.model_box.pack(fill=tk.X, pady=(6, 16))
        self.model_box.bind("<<ComboboxSelected>>", self.change_model)

        self.info = tk.StringVar()
        self.info_label = ttk.Label(panel, textvariable=self.info, justify=tk.LEFT, wraplength=740)
        self.info_label.pack(anchor="w", pady=(0, 16))

        self.manual_buttons_frame = ttk.Frame(panel)
        self.manual_buttons_frame.pack(fill=tk.X, pady=(0, 8))
        self.manual_left_button = ttk.Button(self.manual_buttons_frame, text="Turn left A/←", command=lambda: self.manual_action("left"))
        self.manual_forward_button = ttk.Button(self.manual_buttons_frame, text="Move forward W/↑", command=lambda: self.manual_action("forward"))
        self.manual_right_button = ttk.Button(self.manual_buttons_frame, text="Turn right D/→", command=lambda: self.manual_action("right"))
        self.manual_left_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.manual_forward_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.manual_right_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.manual_buttons = (self.manual_left_button, self.manual_forward_button, self.manual_right_button)

        self.auto_buttons = ttk.Frame(panel)
        self.auto_buttons.pack(fill=tk.X)
        self.start_button = ttk.Button(self.auto_buttons, text="Start", command=self.toggle_running)
        self.start_button.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.step_button = ttk.Button(self.auto_buttons, text="Single step", command=self.single_step)
        self.step_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))
        self.reset_button = ttk.Button(panel, text="Reset maze", command=self.reset)
        self.reset_button.pack(fill=tk.X, pady=(8, 16))

        self.conversation = ConversationView(panel)
        self.conversation.set_ai_name(self._controller_name())
        self.conversation.pack(fill=tk.BOTH, expand=True)

        self.canvas.bind("<Configure>", lambda _event: self.draw())
        self.root.bind("<KeyPress>", self.handle_manual_key)
        self.root.after(50, self.poll_results)
        self.update_control_states()
        self.update_labels()
        self.draw()

    def _new_navigator(self):
        selected_model = self.selected_model.get()
        if selected_model.endswith(POLICY_SUFFIX):
            return SimpleDFSNavigator(self.maze, self.start, self.goal)
        if selected_model.endswith(ONLINE_SUFFIX):
            provider = self.args.model_provider.lower()
            navigator_class = {
                "openai": OpenAINavigator,
                "anthropic": AnthropicNavigator,
            }.get(provider)
            if navigator_class is None:
                raise ValueError(f"Unknown model provider: {self.args.model_provider}")
            return navigator_class(
                selected_model.removesuffix(ONLINE_SUFFIX),
                self.args.api_key,
                self.args.base_url,
            )
        if selected_model.endswith(LOCAL_SUFFIX):
            return OllamaNavigator(
                selected_model.removesuffix(LOCAL_SUFFIX),
                self.args.host,
                num_ctx=getattr(self.args, "context_size", 4096),
                thinking_timeout=getattr(self.args, "thinking_timeout", 600),
            )
        raise ValueError(f"Unknown navigator type: {selected_model}")

    def _current_position(self) -> tuple[int, int]:
        return self.position[0], self.position[1]

    def _controller_name(self) -> str:
        name = self.selected_model.get()
        for suffix in (ONLINE_SUFFIX, LOCAL_SUFFIX, POLICY_SUFFIX):
            if name.endswith(suffix):
                return name.removesuffix(suffix)
        return name

    def _conversation_enabled(self) -> bool:
        return self.selected_model.get() != DFS_MODEL

    def change_model(self, _event=None):
        if self._current_position() == self.goal or not (
            self.running or self.pending or self.stopping or self.animating
        ):
            self.conversation.set_ai_name(self._controller_name())
            self.reset()

    def reset(self):
        self.run_id += 1
        self.animation_id += 1
        self.animating = False
        self.running = False
        self.paused = False
        self.pending = False
        self.stopping = False
        self.model_feedback = None
        self.invalid_output_retries = 0
        self.maze = Maze(self.args.width, self.args.height, self.args.seed)
        self.position = [0, 0]
        self.direction = EAST
        self.visual_position = (0.0, 0.0)
        self.visual_angle = direction_angle(EAST)
        self.step_count = 0
        self.collision_count = 0
        self.collision_feedback_pending = False
        self.collision_flash = 0.0
        self.reuse_last_prompt = False
        self.navigator = self._new_navigator()
        self.start_button.configure(text="Start")
        self.update_control_states()
        self._clear_conversation()
        self.update_labels()
        self.draw()

    def toggle_running(self):
        if self.manual_mode.get() or self._current_position() == self.goal:
            return
        if self.running:
            self._pause_generation()
            return
        if not self.running and (self.pending or self.stopping or self.animating):
            return
        self.paused = False
        self.running = True
        self.request_step()
        self.update_labels()

    def _pause_generation(self):
        self.running = False
        self.paused = True
        if not self.pending:
            self.update_labels()
            return
        self.run_id += 1
        stop_run_id = self.run_id
        self.pending = False
        self.stopping = True
        self.reuse_last_prompt = True
        self.conversation.cancel_generation()
        navigator = self.navigator

        def stop_model():
            error = None
            try:
                navigator.stop_generation()
            except Exception as exc:
                error = exc
            self.stop_results.put((stop_run_id, error))

        threading.Thread(target=stop_model, daemon=True).start()
        self.update_labels()

    def single_step(self):
        if not self.manual_mode.get() and not self.pending and self._current_position() != self.goal:
            self.request_step()

    def change_control_mode(self):
        manual = self.manual_mode.get()
        self.last_manual_mode = manual
        self.reset()

    def update_control_states(self):
        manual = self.manual_mode.get()
        finished = self._current_position() == self.goal
        busy = not manual and (self.running or self.pending or self.stopping or self.animating)
        self.draw_mode_switch()
        self.mode_switch.configure(state="disabled" if busy or finished else "normal")
        self.model_box.configure(
            state="disabled" if manual or (busy and not finished) else "readonly"
        )
        self.start_button.configure(
            text="Pause" if self.running else ("Continue" if self.paused else "Start"),
            state="disabled" if finished or manual or (not self.running and (self.pending or self.stopping or self.animating)) else "normal",
        )
        self.step_button.configure(state="disabled" if finished or manual or busy else "normal")
        self.reset_button.configure(state="normal" if finished else ("disabled" if busy else "normal"))
        for button in self.manual_buttons:
            button.configure(state="normal" if manual and not self.animating and not finished else "disabled")
        if manual:
            self.model_section.pack_forget()
            self.auto_buttons.pack_forget()
            self.conversation.pack_forget()
            if not self.manual_buttons_frame.winfo_manager():
                self.manual_buttons_frame.pack(fill=tk.X, pady=(0, 8), before=self.reset_button)
        else:
            self.manual_buttons_frame.pack_forget()
            if not self.model_section.winfo_manager():
                self.model_section.pack(fill=tk.X, before=self.info_label)
            if not self.auto_buttons.winfo_manager():
                self.auto_buttons.pack(fill=tk.X, before=self.reset_button)
            if not self._conversation_enabled():
                self.conversation.pack_forget()
            elif not self.conversation.winfo_manager():
                self.conversation.pack(fill=tk.BOTH, expand=True, after=self.reset_button)

    def toggle_mode_switch(self, _event=None):
        if not self.manual_mode.get() and (self.running or self.pending or self.stopping or self.animating):
            return
        self.manual_mode.set(not self.manual_mode.get())
        self.change_control_mode()

    def draw_mode_switch(self):
        if not hasattr(self, "mode_switch"):
            return
        canvas = self.mode_switch
        canvas.delete("all")
        manual = self.manual_mode.get()
        auto = not manual
        self.mode_text.set("Manual Mode" if manual else "Auto Mode")
        disabled = self._current_position() == self.goal or (
            auto and (self.running or self.pending or self.stopping or self.animating)
        )
        track = "#d1d1d1" if disabled else ("#0015ff" if auto else "#e9e9ea")
        canvas.create_oval(1, 1, 32, 32, fill=track, outline="")
        canvas.create_oval(21, 1, 52, 32, fill=track, outline="")
        canvas.create_rectangle(16, 1, 37, 32, fill=track, outline="")
        knob_left = 23 if auto else 3
        knob_shadow = "#c4c4c4" if disabled else "#b7b7b7"
        knob = "#eeeeee" if disabled else "#ffffff"
        canvas.create_oval(knob_left + 1, 4, knob_left + 27, 30, fill=knob_shadow, outline="")
        canvas.create_oval(knob_left, 2, knob_left + 27, 29, fill=knob, outline="")

    def manual_action(self, kind: str):
        if (
            not self.manual_mode.get()
            or self.pending
            or self.animating
            or self._current_position() == self.goal
            or self.step_count >= self.args.max_steps
        ):
            return
        front_distance = self.maze.distance_to_wall(*self._current_position(), self.direction)
        self.apply_action(front_distance, Action(kind))

    def handle_manual_key(self, event):
        if not self.manual_mode.get():
            return None
        action = {
            "w": "forward",
            "up": "forward",
            "a": "left",
            "left": "left",
            "d": "right",
            "right": "right",
        }.get(event.keysym.lower())
        if action:
            self.manual_action(action)
            return "break"
        return None

    def _clear_conversation(self):
        self.conversation.clear()

    def _append_user_message(self, prompt: str):
        self.conversation.append_system(prompt)

    def _show_request_prompt(self, prompt: str):
        if self.reuse_last_prompt:
            self.reuse_last_prompt = False
            return
        if self._conversation_enabled():
            self._append_user_message(prompt)

    def _append_notice(self, message: str):
        self.conversation.append_notice(message)

    def _append_instruction(self, action: Action):
        if not self._conversation_enabled():
            return
        labels = {"left": "Turn left", "right": "Turn right", "forward": "Move forward 1 step"}
        symbols = {"left": "↶", "right": "↷", "forward": "↑"}
        self.conversation.append_action(
            symbols.get(action.kind, "•"),
            labels.get(action.kind, action.kind),
        )

    def request_step(self):
        if self.manual_mode.get():
            return
        if self.animating:
            if self.running:
                self.root.after(50, self.request_step)
            return
        if self.pending or self.step_count >= self.args.max_steps or self._current_position() == self.goal:
            self.running = False
            self.start_button.configure(text="Start")
            self.update_labels()
            return
        self.pending = True
        self.thinking_buffer = ""
        self.update_labels()
        run_id = self.run_id
        front_distance = self.maze.distance_to_wall(*self._current_position(), self.direction)
        landmarks = self.visible_landmarks()
        side_walls = self.peripheral_walls()
        path_side_walls = self.forward_peripheral_walls(front_distance)
        collision_feedback = self.collision_feedback_pending
        model_feedback = self.model_feedback
        self.model_feedback = None
        current_position = self._current_position()
        heading = DIR_NAMES[self.direction]
        prompt = self.navigator.build_prompt(
            front_distance,
            landmarks,
            side_walls,
            collision_feedback,
            current_position,
            heading,
            model_feedback,
            path_side_walls,
        )
        self._show_request_prompt(prompt)
        if self._conversation_enabled():
            self.conversation.start_waiting(self._controller_name())
        self.navigator.prepare_generation()

        def decide():
            try:
                action = self.navigator.decide(
                    front_distance,
                    landmarks,
                    side_walls,
                    collision_feedback,
                    current_position,
                    heading,
                    model_feedback,
                    on_progress=lambda kind, text: self.progress_results.put((run_id, kind, text)),
                    path_side_walls=path_side_walls,
                )
                self.results.put((run_id, front_distance, action, None))
            except Exception as exc:  # Ollama may be unavailable; keep the demo usable.
                self.results.put((run_id, front_distance, None, exc))

        threading.Thread(target=decide, daemon=True).start()
        self.conversation.set_status("Waiting")

    def peripheral_walls(self, direction: int | None = None) -> dict[str, bool]:
        direction = self.direction if direction is None else direction
        return {
            "left": self.maze.has_wall(*self._current_position(), (direction - 1) % 4),
            "right": self.maze.has_wall(*self._current_position(), (direction + 1) % 4),
        }

    def forward_peripheral_walls(
        self,
        front_distance: int,
        direction: int | None = None,
    ) -> list[dict[str, bool]]:
        direction = self.direction if direction is None else direction
        x, y = self._current_position()
        dx, dy = DELTAS[direction]
        observations = []
        for _ in range(front_distance):
            x, y = x + dx, y + dy
            observations.append(
                {
                    "left": self.maze.has_wall(x, y, (direction - 1) % 4),
                    "right": self.maze.has_wall(x, y, (direction + 1) % 4),
                }
            )
        return observations

    def visible_landmarks(self, direction: int | None = None) -> dict[str, int]:
        direction = self.direction if direction is None else direction
        landmarks = {}
        for name, target in (("start", self.start), ("goal", self.goal)):
            distance = self.maze.distance_to_target_ahead(*self._current_position(), direction, target)
            if distance is not None:
                landmarks[name] = distance
        return landmarks

    def poll_results(self):
        while True:
            try:
                stop_run_id, stop_error = self.stop_results.get_nowait()
            except queue.Empty:
                break
            if stop_run_id == self.run_id:
                self.stopping = False
                if stop_error is not None:
                    self._append_notice(f"Failed to stop the model: {stop_error}")
                self.update_labels()
        thinking_updated = False
        while True:
            try:
                progress_run_id, kind, text = self.progress_results.get_nowait()
            except queue.Empty:
                break
            if progress_run_id == self.run_id and kind == "thinking":
                self.thinking_buffer += text
                thinking_updated = True
        if thinking_updated:
            self.conversation.update_thinking(self.thinking_buffer)
        try:
            run_id, front_distance, action, error = self.results.get_nowait()
        except queue.Empty:
            self.root.after(50, self.poll_results)
            return
        if run_id != self.run_id:
            self.root.after(50, self.poll_results)
            return
        self.pending = False
        if error is not None:
            if isinstance(error, InvalidModelOutput):
                self.conversation.append_ai_text(error.raw_output)
                self.invalid_output_retries += 1
                self.model_feedback = (
                    f"The previous response could not be parsed: {error}. "
                    "Return only a valid JSON action without explanations, Markdown, or tool calls."
                )
                if self.invalid_output_retries <= 2:
                    self.conversation.set_status("Waiting")
                    self.root.after(350, self.request_step)
                    self.root.after(50, self.poll_results)
                    return
                self._append_notice("The model returned invalid content 3 times in a row; auto retries have stopped.")
                self.invalid_output_retries = 0
            else:
                self.conversation.stop_waiting()
                self._append_notice(f"Model request failed: {error}")
            self.running = False
            self.paused = False
            self.update_labels()
            self.root.after(50, self.poll_results)
            return
        if action is None:
            self.conversation.stop_waiting()
            self._append_notice("The model did not return an executable action.")
            self.running = False
            self.paused = False
            self.update_labels()
            self.root.after(50, self.poll_results)
            return
        self.invalid_output_retries = 0
        self.model_feedback = None
        self._append_instruction(action)
        collided = self.apply_action(front_distance, action)
        if self.running or collided:
            delay = 450 if collided or action.kind in {"left", "right", "forward"} else 250
            self.root.after(delay, self.request_step)
        self.root.after(50, self.poll_results)

    def apply_action(self, front_distance, action):
        if action.kind == "forward" and front_distance == 0:
            self.collision_count += 1
            self.collision_feedback_pending = True
            self.update_labels()
            self.animate_collision()
            return True
        self.collision_feedback_pending = False
        previous_direction = self.direction
        previous_position = self._current_position()
        if action.kind == "left":
            self.direction = (self.direction - 1) % 4
        elif action.kind == "right":
            self.direction = (self.direction + 1) % 4
        else:
            for _ in range(action.steps):
                if self.maze.has_wall(*self._current_position(), self.direction):
                    break
                dx, dy = DELTAS[self.direction]
                self.position[0] += dx
                self.position[1] += dy
        if action.kind in {"left", "right"}:
            self.visual_angle = direction_angle(previous_direction)
        elif action.kind == "forward":
            self.visual_position = (float(previous_position[0]), float(previous_position[1]))
        self.step_count += 1
        if self._current_position() == self.goal or self.step_count >= self.args.max_steps:
            self.running = False
            self.paused = False
            self.start_button.configure(text="Start")
        self.update_labels()
        self.draw()
        if action.kind in {"left", "right"}:
            self.animate_turn(action.kind, previous_direction, self.direction)
        elif action.kind == "forward":
            self.animate_forward(previous_position, self._current_position())
        return False

    def update_labels(self):
        self.update_control_states()
        if self.pending or self.stopping:
            state = "Waiting"
        elif self.running:
            state = "Running"
        elif self.paused:
            state = "Paused"
        else:
            state = "Idle"
        self.conversation.set_status(state)
        self.info.set(
            f"Actions: {self.step_count} / {self.args.max_steps}\n"
            f"Collisions: {self.collision_count}"
        )
        self.draw_model_view()

    def animate_turn(self, kind: str, from_direction: int, to_direction: int):
        self.animation_id += 1
        animation_id = self.animation_id
        self.animating = True
        self.update_control_states()
        frames = 12

        def render_frame(frame: int):
            if animation_id != self.animation_id:
                return
            if frame > frames:
                self.animating = False
                self.visual_angle = direction_angle(to_direction)
                self.draw()
                self.draw_model_view()
                self.update_labels()
                return
            progress = frame / frames
            eased = progress * progress * (3 - 2 * progress)
            turn_angle = -math.pi / 2 if kind == "left" else math.pi / 2
            self.visual_angle = direction_angle(from_direction) + turn_angle * eased
            self.draw()
            self.draw_model_view(kind, progress, from_direction, to_direction)
            self.root.after(30, render_frame, frame + 1)

        render_frame(0)

    def animate_forward(self, from_position: tuple[int, int], to_position: tuple[int, int]):
        self.animation_id += 1
        animation_id = self.animation_id
        self.animating = True
        self.update_control_states()
        frames = 12

        def render_frame(frame: int):
            if animation_id != self.animation_id:
                return
            if frame > frames:
                self.animating = False
                self.visual_position = (float(to_position[0]), float(to_position[1]))
                self.draw()
                self.draw_model_view()
                self.update_labels()
                return
            progress = frame / frames
            eased = progress * progress * (3 - 2 * progress)
            self.visual_position = (
                from_position[0] + (to_position[0] - from_position[0]) * eased,
                from_position[1] + (to_position[1] - from_position[1]) * eased,
            )
            self.draw()
            self.draw_model_view()
            self.root.after(30, render_frame, frame + 1)

        render_frame(0)

    def animate_collision(self):
        self.animation_id += 1
        animation_id = self.animation_id
        self.animating = True
        self.update_control_states()
        shake_offsets = (0, -.075, .065, -.052, .043, -.033, .025, -.018, .012, -.006, 0)
        bounce_offsets = (0, .04, .09, .13, .10, .06, .02, -.025, -.012, 0, 0)
        origin = self._current_position()
        move_x, move_y = DELTAS[self.direction]

        def render_frame(frame: int):
            if animation_id != self.animation_id:
                return
            if frame >= len(shake_offsets):
                self.animating = False
                self.collision_flash = 0.0
                self.visual_angle = direction_angle(self.direction)
                self.visual_position = (float(origin[0]), float(origin[1]))
                self.draw()
                self.draw_model_view()
                self.update_labels()
                return
            view = self.model_view
            view.delete("all")
            width, height = max(1, view.winfo_width()), max(1, view.winfo_height())
            shake = shake_offsets[frame]
            intensity = 1 - frame / len(shake_offsets)
            self.collision_flash = intensity
            self.visual_angle = direction_angle(self.direction) + shake
            bounce = bounce_offsets[frame]
            self.visual_position = (origin[0] + move_x * bounce, origin[1] + move_y * bounce)
            self.draw()
            self._draw_model_scene(direction_angle(self.direction) + shake, width, height, self.direction)
            center_x, center_y = width / 2, height * .48
            burst_radius = 46 + 22 * intensity
            burst_points = []
            for point in range(20):
                angle = -math.pi / 2 + point * math.pi / 10
                radius = burst_radius if point % 2 == 0 else burst_radius * .72
                burst_points.extend(
                    (
                        center_x + math.cos(angle) * radius,
                        center_y + math.sin(angle) * radius,
                    )
                )
            view.create_polygon(
                *burst_points,
                fill="#ffd166",
                outline="#9b2226",
                width=4,
                joinstyle=tk.MITER,
            )
            view.create_text(
                center_x,
                center_y,
                text="BAM!",
                fill="#9b2226",
                font=("Segoe UI Black", max(15, int(15 + 5 * intensity)), "bold"),
            )
            view.create_rectangle(
                3,
                3,
                width - 3,
                height - 3,
                outline="#d62828",
                width=max(5, int(9 * intensity)),
            )
            self.root.after(30, render_frame, frame + 1)

        render_frame(0)

    def draw_model_view(
        self,
        turn_kind: str | None = None,
        progress: float = 1.0,
        from_direction: int | None = None,
        to_direction: int | None = None,
    ):
        if not hasattr(self, "model_view"):
            return
        view = self.model_view
        view.delete("all")
        width, height = max(1, view.winfo_width()), max(1, view.winfo_height())
        if turn_kind is None or from_direction is None or to_direction is None:
            self._draw_model_scene(self.visual_angle, width, height, self.direction)
            return

        eased = progress * progress * (3 - 2 * progress)
        turn_angle = -math.pi / 2 if turn_kind == "left" else math.pi / 2
        camera_angle = direction_angle(from_direction) + turn_angle * eased
        observation_direction = from_direction if progress < .5 else to_direction
        self._draw_model_scene(camera_angle, width, height, observation_direction)

    def _draw_model_scene(self, camera_angle: float, width: int, height: int, observation_direction: int):
        render_first_person(
            self.model_view,
            self.maze,
            self.visual_position,
            camera_angle,
            width,
            height,
            self.start,
            self.goal,
        )

    def draw(self):
        self.canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        cell = max(12, min((width - 24) / self.maze.width, (height - 24) / self.maze.height))
        left = (width - cell * self.maze.width) / 2
        top = (height - cell * self.maze.height) / 2
        self.canvas.create_rectangle(
            left,
            top,
            left + cell * self.maze.width,
            top + cell * self.maze.height,
            fill="#4a3032",
            outline="",
        )
        wall_width = max(6, int(cell * .14))

        def draw_wall(*coordinates):
            self.canvas.create_line(
                *coordinates,
                fill="#b59977",
                width=wall_width,
                capstyle=tk.PROJECTING,
                joinstyle=tk.MITER,
            )

        for y in range(self.maze.height):
            for x in range(self.maze.width):
                x0, y0 = left + x * cell, top + y * cell
                x1, y1 = x0 + cell, y0 + cell
                marker = None
                if (x, y) == self.start:
                    marker = ("#2f8f4e", "S")
                elif (x, y) == self.goal:
                    marker = ("#c43d3d", "E")
                if marker:
                    flag_color, label = marker
                    pole_x = x0 + cell * .38
                    pole_top = y0 + cell * .19
                    pole_bottom = y0 + cell * .80
                    flag_right = pole_x + cell * .42
                    flag_bottom = pole_top + cell * .30
                    self.canvas.create_line(pole_x, pole_top, pole_x, pole_bottom, fill="#17100c", width=max(1, int(cell * .035)))
                    self.canvas.create_polygon(pole_x, pole_top, flag_right, pole_top + cell * .08, pole_x, flag_bottom, fill=flag_color, outline="#17100c", width=1)
                    self.canvas.create_text(pole_x + cell * .14, pole_top + cell * .13, text=label, fill="#fff8eb", font=("Segoe UI", max(4, int(cell * .11)), "bold"))
                if self.maze.has_wall(x, y, 0): draw_wall(x0, y0, x1, y0)
                if self.maze.has_wall(x, y, 1): draw_wall(x1, y0, x1, y1)
                if self.maze.has_wall(x, y, 2): draw_wall(x0, y1, x1, y1)
                if self.maze.has_wall(x, y, 3): draw_wall(x0, y0, x0, y1)

        cx = left + (self.visual_position[0] + .5) * cell
        cy = top + (self.visual_position[1] + .5) * cell
        dx, dy = math.cos(self.visual_angle), math.sin(self.visual_angle)
        radius = cell * .28
        self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius, fill="#2478d4", outline="", width=0)
        self.canvas.create_line(
            cx - dx * cell * .10,
            cy - dy * cell * .10,
            cx + dx * cell * .16,
            cy + dy * cell * .16,
            fill="#ffffff",
            width=max(2, int(cell * .065)),
            arrow=tk.LAST,
            arrowshape=(max(5, int(cell * .13)), max(6, int(cell * .15)), max(3, int(cell * .07))),
        )


def launch_gui(args: argparse.Namespace) -> None:
    from maze_ollama.models import list_llm_models
    from maze_ollama.ollama import ensure_running

    try:
        ensure_running(args.host)
        models = [model + LOCAL_SUFFIX for model in list_llm_models(args.host)]
    except Exception:
        models = []
    hosted_model = args.model_name + ONLINE_SUFFIX
    if args.api_key:
        models.append(hosted_model)
    models.append(DFS_MODEL)
    if not args.api_key:
        models.append(hosted_model)
    root = tk.Tk()
    MazeApp(root, args, models)
    root.mainloop()
