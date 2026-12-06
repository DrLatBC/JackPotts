"""The Train tab: learning runs."""

from __future__ import annotations

import subprocess
import tkinter as tk
from dataclasses import replace
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING

from balatro_bot import jobs, learning, train_options, train_view
from balatro_bot.gui.settings import load_settings, save_settings
from balatro_bot.gui.theme import (
    BG, BORDER, CARD, CARD_HOVER, DIM, FONT, GOLD, GREEN, JOB_COLOURS, MUTED, RED, TEXT, blend, px)
from balatro_bot.gui.widgets import LineChart, fill_cards, stat_cards
from balatro_bot.train_options import BY_FIELD, BY_KEY, OPTIONS
from balatro_bot.train_view import num, pct

if TYPE_CHECKING:
    from balatro_bot.gui.app import ControlPanel


class RunList(tk.Canvas):
    """The learning runs, playing first, then the most recently active. The top row
    starts a new one."""

    ROW = 50

    def __init__(self, master: tk.Misc, on_select, **kw) -> None:
        super().__init__(master, bg=CARD, highlightthickness=0, bd=0, **kw)
        self.on_select = on_select
        self.rows: list[dict] = []
        self.selected: str | None = None
        self.offset = 0
        self.hover = -1
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._click)
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", self._motion)

    def update_rows(self, rows: list[dict], selected: str | None) -> None:
        self.rows, self.selected = rows, selected
        self.redraw()

    def _index(self, y: int) -> int:
        return int((y + self.offset) // px(self.ROW))

    def _wheel(self, e: tk.Event) -> None:
        most = max(0, (len(self.rows) + 1) * px(self.ROW) - self.winfo_height())
        self.offset = max(0, min(most, self.offset - int(e.delta / 120) * px(self.ROW)))
        self.redraw()

    def _motion(self, e: tk.Event) -> None:
        inside = 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height()
        hover = self._index(e.y) if inside else -1
        if hover != self.hover:
            self.hover = hover
            self.redraw()

    def _click(self, e: tk.Event) -> None:
        i = self._index(e.y)
        if i == 0:
            self.on_select(None)
        elif i - 1 < len(self.rows):
            self.on_select(self.rows[i - 1]["run"])

    def redraw(self) -> None:
        self.delete("all")
        w, row_h = self.winfo_width(), px(self.ROW)
        entries = [None] + self.rows
        for i, row in enumerate(entries):
            top = i * row_h - self.offset
            if top + row_h < 0 or top > self.winfo_height():
                continue
            name = None if row is None else row["run"]
            if name == self.selected:
                self.create_rectangle(0, top, w, top + row_h, fill=CARD_HOVER, width=0)
                self.create_rectangle(0, top, px(3), top + row_h, fill=GOLD, width=0)
            elif i == self.hover:
                self.create_rectangle(0, top, w, top + row_h, fill=blend(CARD, CARD_HOVER, 0.5), width=0)
            self.create_line(px(12), top + row_h, w - px(12), top + row_h, fill=BORDER)
            if row is None:
                self.create_text(px(16), top + row_h / 2, text="+   New run", anchor="w",
                                 fill=GOLD if self.selected is None else TEXT, font=(FONT, 10, "bold"))
                continue
            phase = row["phase"]
            r = px(4)
            cy = top + px(17)
            self.create_oval(px(16) - r, cy - r, px(16) + r, cy + r, fill=JOB_COLOURS.get(phase, MUTED),
                             outline="")
            self.create_text(px(28), cy, text=row["run"], anchor="w", fill=TEXT, font=(FONT, 10, "bold"))
            total = row.get("hours total") or 0
            sub = f"u{row.get('update', 0)}  ·  {row.get('hours', 0):.2f} / {total:g} h"
            if row.get("eval"):
                sub += f"  ·  {row['eval']['win rate']:.1%}"
            self.create_text(px(28), top + px(35), text=sub, anchor="w", fill=MUTED, font=(FONT, 8))
            if total:
                bar_w = w - px(28) - px(14)
                self.create_rectangle(px(28), top + row_h - px(5), px(28) + bar_w, top + row_h - px(3),
                                      fill=BORDER, width=0)
                done = max(px(2), int(bar_w * min(row.get("hours", 0) / total, 1)))
                self.create_rectangle(px(28), top + row_h - px(5), px(28) + done, top + row_h - px(3),
                                      fill=JOB_COLOURS.get(phase, MUTED) if phase in jobs.LIVE else MUTED,
                                      width=0)


TONE_COLOURS = {"up": GREEN, "down": RED, "flat": MUTED}
TRAIN_DISK = train_view.LearningDisk()


class TrainTab(tk.Frame):
    """Learning runs: the run list, the chosen run's settings, controls and numbers, and
    its charts by update. What it shows is decided by ``train_view.show``."""

    def __init__(self, master: tk.Misc, panel: "ControlPanel") -> None:
        super().__init__(master, bg=BG)
        self.panel = panel
        self.history = learning.History()
        self.rows: list[dict] = []
        self.state = train_view.TrainState()
        self.launch: jobs.Launch | None = None
        self._build(load_settings())
        self._redraw()

    @property
    def selected(self) -> str | None:
        return self.state.selected

    @property
    def playing(self) -> frozenset[str]:
        return self.state.playing

    def _build(self, s: dict) -> None:
        tip = self.panel._tip
        self.runs = RunList(self, self.select, width=px(250))
        self.runs.pack(side="left", fill="y", padx=(px(12), 0), pady=(px(10), px(10)))
        right = tk.Frame(self, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=px(12), pady=(px(10), px(10)))

        head = tk.Frame(right, bg=BG)
        head.pack(fill="x")
        controls = ttk.Frame(head, style="Card.TFrame", padding=(px(12), px(8)))
        controls.pack(side="left", fill="y")
        source, save = learning.start_choice(s["train_copy"])
        self.vars = {"train_source": tk.StringVar(value=source), "train_save": tk.StringVar(value=save)}
        for o in OPTIONS:
            if o.field and o.field != "train_copy":
                kind = {bool: tk.BooleanVar, int: tk.IntVar, float: tk.DoubleVar}.get(type(o.new), tk.StringVar)
                self.vars[o.field] = kind(value="" if o.key == "run" else s[o.field])
        # The lists are read again each time one opens: runs and their saves appear while the panel is open.
        self.source_input = ttk.Combobox(controls, values=learning.start_sources(), state="readonly", width=14,
                                         textvariable=self.vars["train_source"],
                                         postcommand=lambda: self.source_input.configure(
                                             values=learning.start_sources()))
        self.save_input = ttk.Combobox(controls, state="readonly", width=9, textvariable=self.vars["train_save"],
                                       postcommand=lambda: self._sync_saves())
        tip(self.source_input, "A copy of the bot, or a run's saved update; the run is pulled toward it")
        layout = [["run", "START", "SAVE", "hours", "deck", "stake"],
                  ["method", "decisions_per_step", "games_per_step", "target_change", "beta", "win_bonus"],
                  ["endless_bonus", ("overkill", "overkill_by_ante"), "start_share", "start_pool", "workers",
                   "device"]]
        own = {"START": self.source_input, "SAVE": self.save_input}
        # Each input by the settings key it edits.
        self.inputs: list[tuple[tk.Widget, str]] = [
            (self.source_input, "train_source"), (self.save_input, "train_save")]
        for r, keys in enumerate(layout):
            for col, key in enumerate(keys):
                if key in own:
                    widget, label = own[key], key
                elif isinstance(key, tuple):
                    widget, label = ttk.Frame(controls, style="Card.TFrame"), BY_KEY[key[0]].title
                    for i, k in enumerate(key):
                        self._option_input(widget, BY_KEY[k]).pack(side="left", padx=(px(6) if i else 0, 0))
                else:
                    widget, label = self._option_input(controls, BY_KEY[key]), BY_KEY[key].title
                ttk.Label(controls, text=label, style="Field.TLabel").grid(
                    row=2 * r, column=col, sticky="w", padx=(0, px(12)),
                    pady=(px(8) if r else 0, px(3)))
                widget.grid(row=2 * r + 1, column=col, sticky="w", padx=(0, px(12)))
        self.vars["train_run"].trace_add("write", lambda *_: self._redraw() if self.selected is None else None)
        self.vars["train_source"].trace_add("write", lambda *_: self._sync_saves())
        self.vars["train_hours"].trace_add("write", lambda *_: self._redraw() if self.selected else None)
        self.vars["train_method"].trace_add("write", lambda *_: self._redraw() if self.selected is None else None)
        self._sync_saves()

        buttons = tk.Frame(head, bg=BG)
        buttons.pack(side="left", fill="y", padx=(px(12), 0))
        self.start_btn = ttk.Button(buttons, text="▶  Start", style="Start.TButton", width=8, command=self.start)
        self.start_btn.pack(side="left", fill="y")
        self.resume_btn = ttk.Button(buttons, text="↻  Resume", command=self.resume)
        self.resume_btn.pack(side="left", fill="y", padx=(px(8), 0))
        tip(self.resume_btn, "Carry the run on from its last update, with its own settings")
        self.stop_btn = ttk.Button(buttons, text="■  Stop", style="Stop.TButton", command=self.stop)
        self.stop_btn.pack(side="left", fill="y", padx=(px(8), 0))
        tip(self.stop_btn, "Stop after the current update; Resume carries on")

        state = tk.Frame(right, bg=BG)
        state.pack(fill="x", before=head, pady=(0, px(8)))
        line = tk.Frame(state, bg=BG)
        line.pack(anchor="w")
        self.dot = tk.Label(line, text="●", bg=BG, fg=DIM, font=(FONT, 12))
        self.dot.pack(side="left")
        self.state_text = tk.StringVar()
        tk.Label(line, textvariable=self.state_text, bg=BG, fg=TEXT,
                 font=(FONT, 11, "bold")).pack(side="left", padx=(px(6), 0))
        self.note = tk.StringVar()
        note = tk.Label(state, textvariable=self.note, bg=BG, fg=MUTED, font=(FONT, 9), anchor="w",
                        justify="left")
        note.pack(anchor="w", fill="x")
        note.bind("<Configure>", lambda e: note.configure(wraplength=e.width))
        tip(state, lambda: (jobs.learning_run(self.selected).console_tail() if self.selected else "")
            or "No output yet")

        cards = tk.Frame(right, bg=BG)
        cards.pack(fill="x", pady=(px(10), 0))
        self.card_notes: dict[str, tk.Label] = {}
        self.card_vals, self.card_labels = stat_cards(cards, (
            ("update", "UPDATE"), ("hours", "HOURS"), ("games", "GAMES"), ("points per game", "POINTS"),
            ("agreement", "AGREEMENT"), ("drift", "DRIFT"), ("eval", "EVAL WINS"), ("ante", "EVAL ANTE"),
            ("endless", "ENDLESS")),
            size=12, notes=self.card_notes)
        for key in ("eval", "ante"):
            tip(self.card_labels[key], lambda: self.view.vs_start_tip)
            tip(self.card_notes[key], lambda: self.view.vs_start_tip)
        for widget in (self.card_labels["endless"], self.card_notes["endless"]):
            tip(widget, lambda: self.view.endless_tip)

        charts = tk.Frame(right, bg=BG)
        charts.pack(fill="both", expand=True, pady=(px(10), 0))
        tooltip = self.panel.tooltip
        self.charts = {
            "points per game": LineChart(charts, tooltip, "POINTS PER GAME", num(2)),
            "agreement": LineChart(charts, tooltip, "AGREEMENT WITH THE COPY", pct),
            "drift": LineChart(charts, tooltip, "DRIFT FROM THE COPY", num(4)),
            "eval": LineChart(charts, tooltip, "EVAL WIN RATE", pct),
            "ante": LineChart(charts, tooltip, "EVAL MEAN FINAL ANTE", num(2)),
        }
        for col in range(6):
            charts.columnconfigure(col, weight=1, uniform="chart")
        charts.rowconfigure(0, weight=1)
        charts.rowconfigure(1, weight=1)
        for i, key in enumerate(("points per game", "agreement", "drift")):
            self.charts[key].grid(row=0, column=2 * i, columnspan=2, sticky="nsew",
                                  padx=(0 if i == 0 else px(8), 0), pady=(0, px(8)))
        for i, key in enumerate(("eval", "ante")):
            self.charts[key].grid(row=1, column=3 * i, columnspan=3, sticky="nsew",
                                  padx=(0 if i == 0 else px(8), 0))

    def _option_input(self, parent: tk.Widget, o: train_options.Option) -> tk.Widget:
        """An option's field: a switch, a list of its choices, or a spinbox over its range."""
        var = self.vars[o.field]
        if o.key == "run":
            widget = ttk.Entry(parent, width=o.width, textvariable=var)
        elif o.type is bool:
            widget = ttk.Checkbutton(parent, variable=var, style="Card.TCheckbutton")
        elif o.choices:
            widget = ttk.Combobox(parent, values=list(o.choices), state="readonly", width=o.width,
                                  textvariable=var)
        else:
            lowest, highest, step = o.spin
            widget = ttk.Spinbox(parent, from_=lowest, to=highest, increment=step, width=o.width,
                                 textvariable=var)
        if o.tip:
            self.panel._tip(widget, o.tip)
        self.inputs.append((widget, o.field))
        return widget

    # ── Actions ──

    def select(self, name: str | None) -> None:
        self.state = replace(self.state, selected=name, pinned=True)
        if name is None:
            s = load_settings()
            source, save = learning.start_choice(s["train_copy"])
            self.vars["train_run"].set("")
            self.vars["train_source"].set(source)
            self.vars["train_save"].set(save)
            for field in BY_FIELD:
                if field not in ("train_run", "train_copy"):
                    self.vars[field].set(s[field])
        self.refresh()

    def _sync_saves(self) -> None:
        source = self.vars["train_source"].get()
        saves = learning.start_saves(source) if source else []
        self.save_input.configure(values=saves)
        if self.vars["train_save"].get() not in saves:
            self.vars["train_save"].set(saves[0] if saves else "")

    def _form(self) -> dict:
        """The fields' values by settings key; None for a number field that holds no number."""
        form = {}
        for key, var in self.vars.items():
            try:
                form[key] = var.get()
            except tk.TclError:
                form[key] = None
        return form

    def _settings(self) -> dict:
        return train_view.new_run_settings(self._form(), self.playing, TRAIN_DISK)

    def start(self) -> None:
        if self.selected is not None:
            return
        try:
            settings = self._settings()
        except ValueError as e:
            messagebox.showerror("JackPotts", str(e), parent=self.panel.root)
            return
        if not self.panel._others_ok("learning run"):
            return
        save_settings(settings)
        run = settings["train_run"]
        self._launched(jobs.learning_run(run).spawn(learning.train_command(settings)), run)

    def resume(self) -> None:
        if not self.view.can_resume or not self.panel._others_ok("learning run"):
            return
        name = self.selected
        cmd = learning.resume_command(learning.run_state(name)["args"], float(self.vars["train_hours"].get()))
        self._launched(jobs.learning_run(name).spawn(cmd, append=True), name)

    def _launched(self, proc: subprocess.Popen, run: str) -> None:
        self.launch = jobs.Launch(jobs.learning_run(run), proc)
        self.state = replace(self.state, selected=run, pinned=True)
        self.refresh()

    def stop(self) -> None:
        if not self.view.can_stop:
            return
        if not messagebox.askyesno("JackPotts", f"Stop {self.selected} after this update? "
                                   "It saves, and Resume carries it on.", parent=self.panel.root):
            return
        jobs.learning_run(self.selected).ask("stop")
        self.refresh()

    # ── Refresh ──

    def refresh(self) -> None:
        statuses = learning.read_trainings()
        if self.launch is not None:
            # Over the run's last status, so a resumed run shows its settings while it loads.
            run = self.launch.job.name
            statuses[run] = {**statuses.get(run, {}), "run": run, **self.launch.shown()}
        self.rows = learning.list_runs(statuses)
        self._redraw()
        if self.winfo_ismapped():
            self._fill_charts()

    def _redraw(self) -> None:
        form = self._form()
        view = train_view.show(self.rows, self.state, form, TRAIN_DISK)
        self.view, self.state = view, view.state
        for title, body in view.ended:
            self.panel.tray.notify(title, body)
        self.runs.update_rows(self.rows, self.selected)
        for key, value in view.fields.items():
            if str(form[key]) != str(value):
                self.vars[key].set(value)
        for widget, key in self.inputs:
            widget.state(["!disabled"] if key in view.enabled else ["disabled"])
        for btn, on in ((self.start_btn, view.can_start), (self.resume_btn, view.can_resume),
                        (self.stop_btn, view.can_stop)):
            btn.state(["!disabled"] if on else ["disabled"])
        self.dot.configure(fg=GOLD if view.new else JOB_COLOURS.get(view.phase, MUTED))
        self.state_text.set(view.title)
        self.note.set(view.note)
        fill_cards(self.card_vals, self.card_labels, view.cards)
        for key, (text, tone) in view.card_notes.items():
            self.card_notes[key].configure(text=text, **({"fg": TONE_COLOURS[tone]} if tone else {}))

    def _fill_charts(self) -> None:
        data = self.history.of(self.selected) if self.selected else {"update": [], "points per game": [],
                                                                     "agreement": [], "drift": [], "evals": []}
        for key in ("points per game", "agreement", "drift"):
            self.charts[key].set(data["update"], data[key])
        evals = data["evals"]
        self.charts["eval"].set([e[0] for e in evals], [e[1] for e in evals], [e[2] for e in evals])
        self.charts["ante"].set([e[0] for e in evals], [e[3] for e in evals])

    def mini_line(self) -> tuple[str, str]:
        """The compact view's line: (colour, text)."""
        phase, text = train_view.mini(self.rows)
        return JOB_COLOURS.get(phase, MUTED), text
