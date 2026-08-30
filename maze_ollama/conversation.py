from __future__ import annotations

from datetime import datetime
import time
import tkinter as tk


BACKGROUND = "#f7f8fc"
CARD = "#ffffff"
TEXT = "#182230"
MUTED = "#667085"
PRIMARY = "#2563eb"
USER_BUBBLE = "#2563eb"
AI_BUBBLE = "#ffffff"
BORDER = "#e4e7ec"
ERROR_BACKGROUND = "#fef3f2"
ERROR_TEXT = "#b42318"


def _format_elapsed(seconds: int) -> str:
    minutes, remaining_seconds = divmod(max(0, seconds), 60)
    if minutes:
        return f"{minutes} min {remaining_seconds}s"
    return f"{remaining_seconds}s"


class _ThinkingBlock:
    """A fixed-height, independently scrollable thinking trace."""

    def __init__(self, master: tk.Frame, on_layout):
        self.master = master
        self.on_layout = on_layout
        self.started_at = time.monotonic()
        self.finished_elapsed: int | None = None
        self.timer_job: str | None = None
        self.frame = tk.Frame(
            master,
            background="#fffaeb",
            highlightbackground="#fedf89",
            highlightthickness=1,
        )
        self.frame.pack(fill=tk.X, padx=8, pady=8)
        self.header = tk.Label(
            self.frame,
            background="#fffaeb",
            foreground="#b54708",
            font=("Segoe UI Emoji", 9, "bold"),
            anchor="w",
        )
        self.header.pack(fill=tk.X, padx=10, pady=8)
        trace = tk.Frame(self.frame, background="#fffaeb", width=660, height=60)
        trace.pack(fill=tk.X, padx=10, pady=(0, 10))
        trace.pack_propagate(False)
        self.text = tk.Text(
            trace,
            height=3,
            background="#fffaeb",
            foreground="#7a2e0e",
            font=("Segoe UI", 9),
            wrap=tk.WORD,
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=0,
            state=tk.DISABLED,
        )
        scrollbar = tk.Scrollbar(
            trace,
            orient=tk.VERTICAL,
            command=self.text.yview,
            width=8,
            relief=tk.FLAT,
            borderwidth=0,
        )
        self.text.configure(yscrollcommand=scrollbar.set)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        self.text.bind("<MouseWheel>", self._on_mousewheel)
        self._refresh_header()
        self.timer_job = master.after(1000, self._tick)

    def update(self, text: str):
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert("1.0", text.rstrip())
        self.text.configure(state=tk.DISABLED)
        self.text.yview_moveto(1.0)

    def finish(self):
        if self.finished_elapsed is None:
            self.finished_elapsed = self._elapsed()
        self._cancel_timer()
        self._refresh_header()

    def cancel_timer(self):
        self._cancel_timer()

    def _on_mousewheel(self, event):
        if self.finished_elapsed is not None:
            steps = int(event.delta / 120)
            if steps == 0 and event.delta:
                steps = 1 if event.delta > 0 else -1
            if steps:
                self.text.yview_scroll(-steps, "units")
        return "break"

    def _tick(self):
        self.timer_job = None
        if self.finished_elapsed is not None or not self.frame.winfo_exists():
            return
        self._refresh_header()
        self.timer_job = self.master.after(1000, self._tick)

    def _refresh_header(self):
        elapsed = self.finished_elapsed if self.finished_elapsed is not None else self._elapsed()
        prefix = "Thought for" if self.finished_elapsed is not None else "Thinking for"
        self.header.configure(text=f"💡 {prefix} {_format_elapsed(elapsed)}")

    def _elapsed(self) -> int:
        return max(0, int(time.monotonic() - self.started_at))

    def _cancel_timer(self):
        if self.timer_job is not None:
            self.master.after_cancel(self.timer_job)
            self.timer_job = None


class ConversationView(tk.Frame):
    """A responsive, web-style message stream built with native Tk widgets."""

    def __init__(self, master):
        super().__init__(
            master,
            background=CARD,
            highlightbackground=BORDER,
            highlightthickness=1,
            borderwidth=0,
        )
        self._text_labels: list[tk.Label] = []
        self._ai_name = "AI Player"
        self._waiting_row: tk.Widget | None = None
        self._waiting_bubble: tk.Frame | None = None
        self._waiting_column: tk.Frame | None = None
        self._waiting_dots: tk.Label | None = None
        self._waiting_job: str | None = None
        self._thinking_block: _ThinkingBlock | None = None
        self._follow_latest = True

        header = tk.Frame(self, background=CARD, height=54)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(
            header,
            text="Live conversation",
            background=CARD,
            foreground=TEXT,
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT, padx=(16, 8))
        self._status_frame = tk.Frame(header, background="#f2f4f7")
        self._status_frame.pack(side=tk.RIGHT, padx=14)
        self._status_dot = tk.Label(
            self._status_frame,
            text="●",
            background="#f2f4f7",
            foreground="#98a2b3",
            font=("Segoe UI", 8),
        )
        self._status_dot.pack(side=tk.LEFT, padx=(7, 3), pady=4)
        self._status_label = tk.Label(
            self._status_frame,
            text="Idle",
            background="#f2f4f7",
            foreground="#475467",
            font=("Segoe UI", 8),
        )
        self._status_label.pack(side=tk.LEFT, padx=(0, 7), pady=4)
        tk.Frame(self, height=1, background=BORDER).pack(fill=tk.X)

        body = tk.Frame(self, background=BACKGROUND)
        body.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(body, background=BACKGROUND, highlightthickness=0, borderwidth=0)
        scrollbar = tk.Scrollbar(
            body,
            orient=tk.VERTICAL,
            command=self._on_scrollbar,
            width=10,
            relief=tk.FLAT,
            borderwidth=0,
        )
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.messages = tk.Frame(self.canvas, background=BACKGROUND)
        self._canvas_window = self.canvas.create_window((0, 0), window=self.messages, anchor="nw")
        self.messages.bind("<Configure>", self._update_scroll_region)
        self.canvas.bind("<Configure>", self._resize_messages)
        self.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.clear()

    def set_status(self, text: str):
        styles = {
            "Idle": ("#f2f4f7", "#98a2b3", "#475467"),
            "Running": ("#ecfdf3", "#12b76a", "#027a48"),
            "Waiting": ("#eff8ff", "#2e90fa", "#175cd3"),
            "Paused": ("#fffaeb", "#f79009", "#b54708"),
        }
        if text not in styles:
            raise ValueError(f"Unsupported conversation status: {text}")
        background, dot, foreground = styles[text]
        self._status_frame.configure(background=background)
        self._status_dot.configure(background=background, foreground=dot)
        self._status_label.configure(text=text, background=background, foreground=foreground)

    def set_ai_name(self, name: str):
        self._ai_name = name or "AI Player"

    def clear(self):
        self.stop_waiting()
        for child in self.messages.winfo_children():
            child.destroy()
        self._text_labels.clear()
        self._follow_latest = True
        empty = tk.Frame(self.messages, background=BACKGROUND)
        empty._conversation_empty = True
        empty.pack(fill=tk.X, padx=28, pady=28)
        tk.Label(
            empty,
            text="✦",
            background=BACKGROUND,
            foreground="#98a2b3",
            font=("Segoe UI Symbol", 18),
        ).pack()
        tk.Label(
            empty,
            text="The conversation will appear here once the model starts deciding",
            background=BACKGROUND,
            foreground=MUTED,
            font=("Segoe UI", 9),
        ).pack(pady=(6, 0))
        self._scroll_to_bottom()

    def append_system(self, text: str):
        self._remove_empty_state()
        _, bubble, message_column = self._message_shell("system")
        label = tk.Label(
            bubble,
            text=text.rstrip(),
            background=USER_BUBBLE,
            foreground="#ffffff",
            font=("Segoe UI", 9),
            justify=tk.LEFT,
            anchor="w",
            wraplength=350,
        )
        label.pack(fill=tk.X, padx=13, pady=11)
        self._text_labels.append(label)
        self._sent_time(message_column, "e")
        self._scroll_to_bottom()

    def append_user(self, text: str):
        """Compatibility alias for callers created before system messages were named."""
        self.append_system(text)

    def append_action(self, symbol: str, label: str):
        self._remove_empty_state()
        bubble, message_column = self._pending_ai_message()
        self.finish_thinking()
        command = tk.Frame(bubble, background=AI_BUBBLE)
        command.pack(fill=tk.X, padx=12, pady=(8, 10))
        icon = tk.Label(
            command,
            text=symbol,
            width=2,
            background="#eff4ff",
            foreground=PRIMARY,
            font=("Segoe UI Symbol", 17, "bold"),
        )
        icon.pack(side=tk.LEFT)
        tk.Label(
            command,
            text=label,
            background=AI_BUBBLE,
            foreground=TEXT,
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT, padx=(10, 14))
        self._sent_time(message_column, "w")
        self._release_waiting_message()
        self._scroll_to_bottom()

    def append_ai_text(self, text: str):
        """Show an unparseable model response verbatim in the AI bubble."""
        self._remove_empty_state()
        bubble, message_column = self._pending_ai_message()
        self.finish_thinking()
        label = tk.Label(
            bubble,
            text=text.rstrip() or "(empty output)",
            background=AI_BUBBLE,
            foreground=TEXT,
            font=("Consolas", 9),
            justify=tk.LEFT,
            anchor="w",
            wraplength=350,
        )
        label.pack(fill=tk.X, padx=13, pady=11)
        self._text_labels.append(label)
        self._sent_time(message_column, "w")
        self._release_waiting_message()
        self._scroll_to_bottom()

    def append_notice(self, text: str):
        self.stop_waiting()
        self._remove_empty_state()
        _, bubble, message_column = self._message_shell("system", error=True)
        label = tk.Label(
            bubble,
            text=text.rstrip(),
            background=ERROR_BACKGROUND,
            foreground=ERROR_TEXT,
            font=("Segoe UI", 9),
            justify=tk.LEFT,
            anchor="w",
            wraplength=390,
        )
        label.pack(fill=tk.X, padx=13, pady=11)
        self._text_labels.append(label)
        self._sent_time(message_column, "e")
        self._scroll_to_bottom()

    def start_waiting(self, ai_name: str | None = None):
        self.stop_waiting()
        self._remove_empty_state()
        if ai_name is not None:
            self.set_ai_name(ai_name)
        row, bubble, message_column = self._message_shell("ai")
        self._waiting_row = row
        self._waiting_bubble = bubble
        self._waiting_column = message_column
        dots = tk.Label(
            bubble,
            text="●  ●  ●",
            background=AI_BUBBLE,
            foreground="#98a2b3",
            font=("Segoe UI", 7),
        )
        dots.pack(anchor="w", padx=13, pady=(2, 13))
        self._waiting_dots = dots

        def animate(frame=0):
            if self._waiting_row is not row or not row.winfo_exists():
                return
            dots.configure(
                text="  ".join("●" if index == frame % 3 else "•" for index in range(3)),
                foreground=PRIMARY,
            )
            self._waiting_job = self.after(280, animate, frame + 1)

        animate()
        self._scroll_to_bottom()

    def stop_waiting(self):
        self._cancel_waiting_jobs()
        if self._waiting_row is not None:
            if self._waiting_row.winfo_exists():
                self._waiting_row.destroy()
        self._clear_waiting_references()

    def update_thinking(self, text: str):
        if self._waiting_bubble is None or not self._waiting_bubble.winfo_exists():
            return
        if self._thinking_block is None:
            self._remove_waiting_dots()
            self._thinking_block = _ThinkingBlock(self._waiting_bubble, self._scroll_to_bottom)
        self._thinking_block.update(text)
        self._scroll_to_bottom()

    def finish_thinking(self):
        if self._thinking_block is None:
            self._remove_waiting_dots()
            return
        self._thinking_block.finish()

    def cancel_generation(self):
        """Finalize a partial thinking trace or remove a response that never started."""
        if self._thinking_block is None:
            self.stop_waiting()
            return
        self.finish_thinking()
        self._release_waiting_message()
        self._scroll_to_bottom()

    def _pending_ai_message(self) -> tuple[tk.Frame, tk.Frame]:
        if self._waiting_bubble is not None and self._waiting_column is not None:
            self._remove_waiting_dots()
            return self._waiting_bubble, self._waiting_column
        _, bubble, message_column = self._message_shell("ai")
        return bubble, message_column

    def _remove_waiting_dots(self):
        if self._waiting_job is not None:
            self.after_cancel(self._waiting_job)
            self._waiting_job = None
        if self._waiting_dots is not None and self._waiting_dots.winfo_exists():
            self._waiting_dots.destroy()
        self._waiting_dots = None

    def _cancel_waiting_jobs(self):
        self._remove_waiting_dots()
        if self._thinking_block is not None:
            self._thinking_block.cancel_timer()

    def _release_waiting_message(self):
        self._cancel_waiting_jobs()
        self._clear_waiting_references()

    def _clear_waiting_references(self):
        self._waiting_row = None
        self._waiting_bubble = None
        self._waiting_column = None
        self._waiting_dots = None
        self._thinking_block = None

    def _message_shell(self, role: str, error: bool = False) -> tuple[tk.Frame, tk.Frame, tk.Frame]:
        row = tk.Frame(self.messages, background=BACKGROUND)
        row.pack(fill=tk.X, padx=12, pady=(10, 2))
        content = tk.Frame(row, background=BACKGROUND)
        content.pack(anchor="e" if role == "system" else "w")
        identity = self._identity(content, role)
        message_column = tk.Frame(content, background=BACKGROUND)
        if role == "system":
            identity.pack(side=tk.RIGHT, anchor="n", padx=(8, 0))
        else:
            identity.pack(side=tk.LEFT, anchor="n", padx=(0, 8))
        identity.update_idletasks()
        avatar_top = identity._avatar.winfo_y()
        if role == "system":
            message_column.pack(side=tk.RIGHT, anchor="n", pady=(avatar_top, 0))
        else:
            message_column.pack(side=tk.LEFT, anchor="n", pady=(avatar_top, 0))
        bubble_background = ERROR_BACKGROUND if error else (USER_BUBBLE if role == "system" else AI_BUBBLE)
        bubble = tk.Frame(
            message_column,
            background=bubble_background,
            highlightbackground=ERROR_TEXT if error else BORDER,
            highlightthickness=1 if role == "ai" or error else 0,
        )
        bubble.pack(anchor="e" if role == "system" else "w")
        return row, bubble, message_column

    def _identity(self, master, role: str) -> tk.Frame:
        identity = tk.Frame(master, background=BACKGROUND)
        tk.Label(
            identity,
            text="System" if role == "system" else self._ai_name,
            background=BACKGROUND,
            foreground=MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(pady=(0, 3))
        avatar = tk.Canvas(
            identity,
            width=36,
            height=36,
            background=BACKGROUND,
            highlightthickness=0,
            borderwidth=0,
        )
        avatar.pack()
        identity._avatar = avatar
        if role == "system":
            avatar.create_oval(1, 1, 35, 35, fill=PRIMARY, outline="")
            avatar.create_polygon(18, 8, 27, 12, 25, 24, 18, 29, 11, 24, 9, 12, fill="#ffffff", outline="")
            avatar.create_line(14, 18, 17, 21, 23, 14, fill=PRIMARY, width=2)
        else:
            avatar.create_oval(1, 1, 35, 35, fill="#ffffff", outline="")
            avatar.create_line(18, 7, 18, 11, fill=PRIMARY, width=2)
            avatar.create_oval(16, 5, 20, 9, fill=PRIMARY, outline="")
            avatar.create_rectangle(9, 11, 27, 26, outline=PRIMARY, width=2)
            avatar.create_oval(13, 16, 16, 19, fill=PRIMARY, outline="")
            avatar.create_oval(20, 16, 23, 19, fill=PRIMARY, outline="")
            avatar.create_line(13, 22, 23, 22, fill=PRIMARY, width=2)
        return identity

    @staticmethod
    def _sent_time(master, anchor: str):
        tk.Label(
            master,
            text=f"{datetime.now():%H:%M:%S}",
            background=BACKGROUND,
            foreground="#98a2b3",
            font=("Segoe UI", 8),
        ).pack(anchor=anchor, pady=(3, 0))

    def _remove_empty_state(self):
        children = self.messages.winfo_children()
        if len(children) == 1 and getattr(children[0], "_conversation_empty", False):
            children[0].destroy()

    def _resize_messages(self, event):
        self.canvas.itemconfigure(self._canvas_window, width=event.width)
        wraplength = max(180, min(390, event.width - 112))
        for label in self._text_labels:
            if label.winfo_exists():
                label.configure(wraplength=wraplength)

    def _update_scroll_region(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _scroll_to_bottom(self):
        if not self._follow_latest:
            return
        self.update_idletasks()
        self._update_scroll_region()
        self.canvas.yview_moveto(1.0)

    def _on_scrollbar(self, *args):
        self.canvas.yview(*args)
        self.update_idletasks()
        self._follow_latest = self.canvas.yview()[1] >= .999

    def _on_mousewheel(self, event):
        try:
            left = self.winfo_rootx()
            top = self.winfo_rooty()
            right = left + self.winfo_width()
            bottom = top + self.winfo_height()
        except tk.TclError:
            return None
        if left <= event.x_root < right and top <= event.y_root < bottom:
            steps = int(event.delta / 120)
            if steps == 0 and event.delta:
                steps = 1 if event.delta > 0 else -1
            if steps:
                self.canvas.yview_scroll(-steps * 3, "units")
                self.update_idletasks()
                self._follow_latest = self.canvas.yview()[1] >= .999
                return "break"
        return None
