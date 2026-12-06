"""Widgets both tabs use: the tooltip, the line chart, stat cards and the progress bar."""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont

from balatro_bot.gui.theme import BORDER, CARD, DIM, FONT, GOLD, MUTED, TEXT, blend, px


class Tooltip:
    def __init__(self, root: tk.Misc) -> None:
        self.win = tk.Toplevel(root)
        self.win.withdraw()
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.label = tk.Label(self.win, bg=BORDER, fg=TEXT, font=(FONT, 9), padx=px(8), pady=px(4),
                              justify="left", wraplength=px(360))
        self.label.pack()
        self.text = ""

    def show(self, text: str, x: int, y: int) -> None:
        if not text:
            self.hide()
            return
        if text != self.text:
            self.label.configure(text=text)
            self.text = text
        self.win.geometry(f"+{x + px(14)}+{y + px(16)}")
        self.win.deiconify()
        self.win.lift()

    def hide(self) -> None:
        self.text = ""
        self.win.withdraw()


class LineChart(tk.Canvas):
    """One measure by update: a gold line (dots when there are few points), a recessive
    grid, the latest value in the corner, and a crosshair with the value on hover.
    ``band`` shades a ± range around each point."""

    def __init__(self, master: tk.Misc, tooltip: Tooltip, title: str, fmt, **kw) -> None:
        super().__init__(master, bg=CARD, highlightthickness=0, bd=0, **kw)
        self.tooltip, self.title, self.fmt = tooltip, title, fmt
        self.xs: list[float] = []
        self.ys: list[float] = []
        self.band: list[float] | None = None
        self._pts: list[tuple[float, float]] = []
        self._plot = (0, 0)
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", self._leave)

    def set(self, xs, ys, band=None) -> None:
        keep = [i for i, (x, y) in enumerate(zip(xs, ys)) if x is not None and y is not None]
        new = ([xs[i] for i in keep], [ys[i] for i in keep], None if band is None else [band[i] for i in keep])
        if new != (self.xs, self.ys, self.band):
            self.xs, self.ys, self.band = new
            self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        self._pts = []
        if w < px(60) or h < px(60):
            return
        self.create_text(px(12), px(13), text=self.title, anchor="w", fill=MUTED, font=(FONT, 8, "bold"))
        if not self.ys:
            self.create_text(w / 2, h / 2 + px(6), text="No data yet", fill=DIM, font=(FONT, 9))
            return
        right_pad, top, bottom = px(14), px(30), h - px(20)
        self.create_text(w - right_pad, px(13), text=self.fmt(self.ys[-1]), anchor="e", fill=TEXT,
                         font=(FONT, 10, "bold"))
        band = self.band or [0.0] * len(self.ys)
        lo = min(y - b for y, b in zip(self.ys, band))
        hi = max(y + b for y, b in zip(self.ys, band))
        if hi - lo < 1e-12:
            hi, lo = hi + max(abs(hi) * 0.05, 1e-6), lo - max(abs(lo) * 0.05, 1e-6)
        margin = (hi - lo) * 0.08
        lo, hi = lo - margin, hi + margin
        label_w = max(tkfont.Font(family=FONT, size=7).measure(self.fmt(v)) for v in (lo, hi, (lo + hi) / 2))
        left, right = px(16) + label_w, w - right_pad
        x0, x1 = min(self.xs), max(self.xs)
        span_x = (x1 - x0) or 1

        def X(x):
            return left + (x - x0) / span_x * (right - left) if x1 > x0 else (left + right) / 2

        def Y(y):
            return bottom - (y - lo) / (hi - lo) * (bottom - top)

        for frac in (0.0, 0.5, 1.0):
            value = lo + (hi - lo) * frac
            self.create_line(left, Y(value), right, Y(value), fill=BORDER)
            self.create_text(left - px(6), Y(value), text=self.fmt(value), anchor="e", fill=DIM,
                             font=(FONT, 7))
        self.create_text(left, bottom + px(4), text=f"u{x0:g}", anchor="nw", fill=DIM, font=(FONT, 7))
        if x1 > x0:
            self.create_text(right, bottom + px(4), text=f"u{x1:g}", anchor="ne", fill=DIM, font=(FONT, 7))
        pts = [(X(x), Y(y)) for x, y in zip(self.xs, self.ys)]
        if self.band:
            shade = blend(CARD, GOLD, 0.25)
            upper = [(X(x), Y(y + b)) for x, y, b in zip(self.xs, self.ys, self.band)]
            lower = [(X(x), Y(y - b)) for x, y, b in zip(self.xs, self.ys, self.band)]
            if len(pts) > 1:
                self.create_polygon(*[c for p in upper + lower[::-1] for c in p], fill=shade, outline="")
            else:
                self.create_line(upper[0][0], upper[0][1], lower[0][0], lower[0][1], fill=shade, width=px(6))
        if len(pts) > 1:
            self.create_line(*[c for p in pts for c in p], fill=GOLD, width=px(2), capstyle="round",
                             joinstyle="round")
        if len(pts) <= 30:
            r = px(4)
            for x, y in pts:
                self.create_oval(x - r, y - r, x + r, y + r, fill=GOLD, outline=CARD, width=px(2))
        self._pts, self._plot = pts, (top, bottom)

    def _motion(self, e: tk.Event) -> None:
        self.delete("hover")
        if not self._pts:
            return
        i = min(range(len(self._pts)), key=lambda k: abs(self._pts[k][0] - e.x))
        x, y = self._pts[i]
        top, bottom = self._plot
        self.create_line(x, top, x, bottom, fill=MUTED, dash=(2, 3), tags="hover")
        r = px(5)
        self.create_oval(x - r, y - r, x + r, y + r, fill=GOLD, outline=TEXT, width=1, tags="hover")
        text = f"Update {self.xs[i]:g}: {self.fmt(self.ys[i])}"
        if self.band:
            text += f" ± {self.fmt(self.band[i])}"
        self.tooltip.show(text, e.x_root, e.y_root)

    def _leave(self, _e: tk.Event) -> None:
        self.delete("hover")
        self.tooltip.hide()


def stat_cards(parent: tk.Misc, specs, *, size: int = 13, notes: dict | None = None) -> tuple[dict, dict]:
    """A row of stat cards: big value over a small caption. Returns their value vars and
    labels. With ``notes``, each card also gets a small line under its caption, its label
    stored there by key."""
    values, labels = {}, {}
    for col, (key, name) in enumerate(specs):
        parent.columnconfigure(col, weight=1, uniform="card")
        card = tk.Frame(parent, bg=CARD, padx=px(14), pady=px(6))
        card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else px(8), 0))
        var = tk.StringVar(value="—")
        lbl = tk.Label(card, textvariable=var, bg=CARD, fg=DIM, font=(FONT, size, "bold"), anchor="w")
        lbl.pack(anchor="w", fill="x")
        tk.Label(card, text=name, bg=CARD, fg=MUTED, font=(FONT, 8, "bold")).pack(anchor="w")
        if notes is not None:
            notes[key] = tk.Label(card, text="", bg=CARD, fg=MUTED, font=(FONT, 8))
            notes[key].pack(anchor="w")
        values[key], labels[key] = var, lbl
    return values, labels


def fill_cards(values: dict, labels: dict, shown: dict) -> None:
    for key, var in values.items():
        var.set(shown.get(key, "—"))
        labels[key].configure(fg=GOLD if key in shown else DIM)


def bar(canvas: tk.Canvas, frac: float) -> None:
    canvas.update_idletasks()
    w, h = canvas.winfo_width(), px(4)
    canvas.create_rectangle(0, 0, w, h, fill=BORDER, width=0)
    if frac > 0:
        canvas.create_rectangle(0, 0, max(px(2), int(w * min(frac, 1))), h, fill=GOLD, width=0)
