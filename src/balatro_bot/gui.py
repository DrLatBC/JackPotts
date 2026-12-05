"""Desktop control panel for learning runs and the stream.

Each job runs as its own windowless process, so closing this window never stops one;
reopening it picks the jobs back up from their status files.

Launch with the repo's .venv pythonw (no console):
    .venv\\Scripts\\pythonw.exe -m balatro_bot.gui
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import threading
import tkinter as tk
import webbrowser
from ctypes import wintypes
from dataclasses import replace
from pathlib import Path
from tkinter import font as tkfont
from tkinter import messagebox, ttk

import httpx

from balatro_bot import jobs, learning, train_options, train_view, twitch
from balatro_bot.eval_compare import describe
from balatro_bot.learning_sync import Uploader as LearningUploader
from balatro_bot.config import LOG_DIR, venv_python
from balatro_bot.train_options import BY_FIELD, BY_KEY, DECKS, OPTIONS, STAKES
from balatro_bot.train_view import num, pct

ICON_FILE = Path(__file__).parent / "assets" / "jackpotts.ico"
# Without its own app ID, Windows groups the window under pythonw.exe and shows Python's icon.
APP_ID = "DrLatBC.JackPotts.ControlPanel"
SETTINGS_FILE = LOG_DIR / "gui_settings.json"
DASHBOARD_URL = "https://jackpotts.drlat.dev/training"
REFRESH_MS = 2000

DEFAULTS = {**train_options.panel_defaults(),
            "stream_source": "", "stream_checkpoint": "latest", "stream_deck": "BLUE",
            "stream_stake": "WHITE", "stream_delay": 1.5}


# Dashboard palette
BG = "#1a1a2e"
CARD = "#1f2b47"
CARD_HOVER = "#26345a"
BORDER = "#2a3550"
TEXT = "#e0e0e0"
MUTED = "#8892a4"
DIM = "#5a6478"
GOLD = "#d4a843"
GREEN = "#4caf50"
RED = "#e74c3c"
BLUE = "#3498db"
PURPLE = "#9b59b6"
PURPLE_FILL = "#33284d"
YELLOW = "#f1c40f"

# A job's phase (``jobs.PHASES``), plus "idle" (no job) and "outside" (one this panel
# didn't start).
JOB_COLOURS = {"idle": DIM, "starting": BLUE, "running": GREEN, "stopping": YELLOW,
               "stopped": MUTED, "finished": GOLD, "failed": RED, "outside": PURPLE}

FONT = "Segoe UI"
FULL_MIN = (1060, 660)  # the full view's smallest size, at 96 dpi

# Screen pixels per 96-dpi pixel; set once the window exists. Sizes below are
# written at 96 dpi and pass through px() so the panel stays sharp and in
# proportion on scaled displays.
_scale = 1.0


def px(n: float) -> int:
    return int(round(n * _scale))


def load_settings() -> dict:
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    return {**DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}}


def save_settings(changes: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps({**load_settings(), **changes}), encoding="utf-8")


# ── Tray icon ──

_WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class _WndClass(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT), ("lpfnWndProc", _WNDPROC), ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR),
    ]


class _NotifyIconData(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD), ("hWnd", wintypes.HWND), ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT), ("uCallbackMessage", wintypes.UINT), ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128), ("dwState", wintypes.DWORD), ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256), ("uTimeout", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64), ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", ctypes.c_byte * 16), ("hBalloonIcon", wintypes.HICON),
    ]


_user32, _shell32 = ctypes.windll.user32, ctypes.windll.shell32
_user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.DefWindowProcW.restype = ctypes.c_ssize_t
_user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
_user32.CreateWindowExW.restype = wintypes.HWND
_user32.FindWindowW.restype = wintypes.HWND
_user32.RegisterClassW.argtypes = [ctypes.POINTER(_WndClass)]
_user32.RegisterClassW.restype = wintypes.ATOM
ctypes.windll.kernel32.GetModuleHandleW.restype = wintypes.HMODULE
_user32.LoadImageW.restype = wintypes.HANDLE
_user32.CreatePopupMenu.restype = wintypes.HMENU
_user32.DestroyMenu.argtypes = [wintypes.HMENU]
_user32.DestroyWindow.argtypes = _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
_user32.TrackPopupMenu.argtypes = [
    wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.LPVOID]
_user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]

TRAY_CLASS = "JackPottsTray"
WM_TRAY = 0x8001  # WM_APP + 1: clicks on the tray icon
WM_SHOW_PANEL = 0x8002  # WM_APP + 2: a second launch asking this panel to come forward
_MENU_OPEN, _MENU_QUIT = 1, 2


def show_running_panel() -> bool:
    """Bring forward a panel that is already running; False when there is none."""
    hwnd = _user32.FindWindowW(TRAY_CLASS, None)
    return bool(hwnd) and bool(_user32.PostMessageW(hwnd, WM_SHOW_PANEL, 0, 0))


class TrayIcon:
    """The panel's tray icon: click to open, right-click for Open and Quit, and job notifications.

    Its hidden window lives on Tk's thread, so Tk's event loop delivers the
    clicks and the callbacks can touch Tk directly.
    """

    def __init__(self, on_open, on_quit) -> None:
        self.on_open, self.on_quit = on_open, on_quit
        self._proc = _WNDPROC(self._wndproc)  # held so ctypes doesn't free the callback
        self._taskbar_created = _user32.RegisterWindowMessageW("TaskbarCreated")
        wc = _WndClass(lpfnWndProc=self._proc, lpszClassName=TRAY_CLASS,
                       hInstance=ctypes.windll.kernel32.GetModuleHandleW(None))
        _user32.RegisterClassW(ctypes.byref(wc))
        # A plain hidden window rather than a message-only one: the tray menu
        # needs a window that can take the foreground to close on outside clicks.
        self.hwnd = _user32.CreateWindowExW(0, TRAY_CLASS, "JackPotts", 0, 0, 0, 0, 0,
                                            None, None, wc.hInstance, None)
        self.data = _NotifyIconData(cbSize=ctypes.sizeof(_NotifyIconData), hWnd=self.hwnd, uID=1,
                                    uFlags=0x1 | 0x2 | 0x4,  # NIF_MESSAGE | NIF_ICON | NIF_TIP
                                    uCallbackMessage=WM_TRAY, szTip="JackPotts")
        self.data.hIcon = _user32.LoadImageW(None, str(ICON_FILE), 1, 0, 0, 0x10 | 0x40)  # file, default size
        _shell32.Shell_NotifyIconW(0, ctypes.byref(self.data))  # NIM_ADD

    def notify(self, title: str, message: str) -> None:
        self.data.uFlags |= 0x10  # NIF_INFO
        self.data.szInfoTitle = title[:63]
        self.data.szInfo = message[:255]
        self.data.dwInfoFlags = 0x1  # NIIF_INFO
        _shell32.Shell_NotifyIconW(1, ctypes.byref(self.data))  # NIM_MODIFY
        self.data.uFlags &= ~0x10

    def close(self) -> None:
        _shell32.Shell_NotifyIconW(2, ctypes.byref(self.data))  # NIM_DELETE
        _user32.DestroyWindow(self.hwnd)

    def _menu(self) -> None:
        menu = _user32.CreatePopupMenu()
        _user32.AppendMenuW(menu, 0, _MENU_OPEN, "Open")
        _user32.AppendMenuW(menu, 0, _MENU_QUIT, "Quit panel")
        pt = wintypes.POINT()
        _user32.GetCursorPos(ctypes.byref(pt))
        _user32.SetForegroundWindow(self.hwnd)
        choice = _user32.TrackPopupMenu(menu, 0x100 | 0x2, pt.x, pt.y, 0, self.hwnd, None)  # RETURNCMD | RIGHTBUTTON
        _user32.PostMessageW(self.hwnd, 0, 0, 0)  # WM_NULL, so the menu closes properly next time
        _user32.DestroyMenu(menu)
        if choice == _MENU_OPEN:
            self.on_open()
        elif choice == _MENU_QUIT:
            self.on_quit()

    def _wndproc(self, hwnd, msg, wparam, lparam):
        if msg == WM_TRAY:
            event = lparam & 0xFFFF
            if event == 0x202:  # WM_LBUTTONUP
                self.on_open()
            elif event == 0x205:  # WM_RBUTTONUP
                self._menu()
            return 0
        if msg == WM_SHOW_PANEL:
            self.on_open()
            return 0
        if msg == self._taskbar_created:  # Explorer restarted and dropped the icon
            _shell32.Shell_NotifyIconW(0, ctypes.byref(self.data))
            return 0
        return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)


# ── Widgets ──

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


# ── Learning runs and the stream ──


def _blend(a: str, b: str, t: float) -> str:
    """The colour ``t`` of the way from ``a`` to ``b``."""
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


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
            shade = _blend(CARD, GOLD, 0.25)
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
                self.create_rectangle(0, top, w, top + row_h, fill=_blend(CARD, CARD_HOVER, 0.5), width=0)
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


def _stat_cards(parent: tk.Misc, specs, *, size: int = 13, notes: dict | None = None) -> tuple[dict, dict]:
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


def _fill_cards(values: dict, labels: dict, shown: dict) -> None:
    for key, var in values.items():
        var.set(shown.get(key, "—"))
        labels[key].configure(fg=GOLD if key in shown else DIM)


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
        self.card_vals, self.card_labels = _stat_cards(cards, (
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
        _fill_cards(self.card_vals, self.card_labels, view.cards)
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


OUTCOME_COLOURS = {"won": GREEN, "lost": MUTED, "divergence": RED, "error": RED, "stuck": YELLOW,
                   "not ported": YELLOW, "stopped": DIM}


class RecentStream(tk.Canvas):
    """The stream's latest games: outcome, where it ended, the seed and the save that played."""

    ROW = 30

    def __init__(self, master: tk.Misc, tooltip: Tooltip, **kw) -> None:
        super().__init__(master, bg=CARD, highlightthickness=0, bd=0, **kw)
        self.tooltip = tooltip
        self.games: list[dict] = []
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda _e: self.tooltip.hide())

    def update_games(self, games: list[dict]) -> None:
        if games != self.games:
            self.games = games
            self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        w = self.winfo_width()
        self.create_text(px(14), px(16), text="RECENT GAMES", anchor="w", fill=MUTED, font=(FONT, 8, "bold"))
        if not self.games:
            self.create_text(w / 2, px(60), text="None yet", fill=DIM, font=(FONT, 10))
            return
        cols = (px(30), px(170), px(300), px(430))
        for i, g in enumerate(self.games):
            top = px(32) + i * px(self.ROW)
            mid = top + px(self.ROW) / 2
            r = px(4)
            self.create_oval(px(16) - r, mid - r, px(16) + r, mid + r,
                             fill=OUTCOME_COLOURS.get(g["outcome"], MUTED), outline="")
            if g["outcome"] != "won":
                where = f"{g['outcome']}, ante {g.get('ante', '?')}"
            else:
                where = f"won, endless ante {g['endless ante']}" if "endless ante" in g else "won"
            self.create_text(cols[0], mid, text=where, anchor="w", fill=TEXT, font=(FONT, 10))
            self.create_text(cols[1], mid, text=g.get("seed", ""), anchor="w", fill=MUTED, font=(FONT, 9))
            self.create_text(cols[2], mid, text=g.get("checkpoint", ""), anchor="w", fill=MUTED, font=(FONT, 9))
            self.create_text(cols[3], mid, text=f"{g.get('steps', 0)} moves", anchor="w", fill=DIM,
                             font=(FONT, 9))
            self.create_line(px(12), top + px(self.ROW), w - px(12), top + px(self.ROW), fill=BORDER)

    def _motion(self, e: tk.Event) -> None:
        i = int((e.y - px(32)) // px(self.ROW))
        if 0 <= i < len(self.games) and e.y >= px(32):
            g = self.games[i]
            text = g.get("error") or f"{g['outcome']} in {g.get('seconds', 0):.0f}s"
            if g.get("endless cut") and not g.get("error"):
                text += f", endless part ended: {g['endless cut']}"
            if g.get("bundle"):
                text += f"\n{g['bundle']}"
            self.tooltip.show(text, e.x_root, e.y_root)
        else:
            self.tooltip.hide()


class TwitchDialog:
    """The Twitch bot's settings: on or off, the Twitch app and login, the stream title,
    and the OBS scenes it switches between runs. Saved to ``bot_log/twitch/config.json``;
    the next stream started reads them."""

    FIELDS = (("client_id", "TWITCH APP CLIENT ID", 34,
               "dev.twitch.tv/console > Applications > Register: Client Type Public, "
               "OAuth Redirect URL http://localhost"),
              ("title", "STREAM TITLE", 34,
               "Set after each run ends; blank leaves it alone. {games} {wins} {rate} {model}"),
              ("obs_port", "OBS PORT", 6, "OBS > Tools > WebSocket Server Settings"),
              ("obs_password", "OBS PASSWORD", 20, "The WebSocket server's password"),
              ("obs_game_scene", "GAME SCENE", 20, "The scene the stream runs in"),
              ("obs_break_scene", "BETWEEN-RUNS SCENE", 20,
               "Shown when a run ends, then back to the game scene; blank turns scene switching off"),
              ("obs_break_seconds", "SECONDS", 6, "How long the between-runs scene shows"))

    def __init__(self, panel: "ControlPanel") -> None:
        self.panel = panel
        self.win = tk.Toplevel(panel.root, bg=BG)
        self.win.title("Twitch")
        self.win.transient(panel.root)
        self.win.resizable(False, False)
        self.login_text = tk.StringVar()
        self.login_result: tuple[str, str] | None = None
        self.cancel = threading.Event()
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        config = twitch.load_config()

        card = ttk.Frame(self.win, style="Card.TFrame", padding=(px(16), px(12)))
        card.pack(fill="both", padx=px(12), pady=px(12))
        self.on = tk.BooleanVar(value=bool(config["enabled"]))
        ttk.Checkbutton(card, text="Run the chat bot with the stream", variable=self.on,
                        style="Card.TCheckbutton").grid(row=0, column=0, columnspan=2, sticky="w")
        self.vars: dict[str, tk.StringVar] = {}
        row = 1
        for key, label, width, hint in self.FIELDS:
            ttk.Label(card, text=label, style="Field.TLabel").grid(
                row=row, column=0, sticky="w", pady=(px(10), px(2)))
            var = tk.StringVar(value=str(config[key]))
            entry = ttk.Entry(card, width=width, textvariable=var, show="•" if key == "obs_password" else "")
            entry.grid(row=row + 1, column=0, columnspan=2, sticky="w")
            panel._tip(entry, hint)
            self.vars[key] = var
            row += 2
            if key == "client_id":
                line = tk.Frame(card, bg=CARD)
                line.grid(row=row, column=0, columnspan=2, sticky="we", pady=(px(8), 0))
                self.login_btn = ttk.Button(line, text="Log in", command=self.login)
                self.login_btn.pack(side="left")
                tk.Label(line, textvariable=self.login_text, bg=CARD, fg=MUTED, font=(FONT, 9),
                         justify="left", anchor="w", wraplength=px(300)).pack(side="left", padx=(px(8), 0))
                row += 1
        self._show_login()

        buttons = tk.Frame(self.win, bg=BG)
        buttons.pack(fill="x", padx=px(12), pady=(0, px(12)))
        ttk.Button(buttons, text="Save", style="Start.TButton", command=self.save).pack(side="right")
        ttk.Button(buttons, text="Cancel", command=self.close).pack(side="right", padx=(0, px(8)))

    def _show_login(self) -> None:
        who = twitch.logged_in_as()
        self.login_text.set(f"Logged in as {who}" if who else "Not logged in")

    def _values(self) -> dict:
        out: dict = {"enabled": self.on.get()}
        for key, var in self.vars.items():
            out[key] = var.get().strip()
        try:
            out["obs_port"] = int(out["obs_port"] or twitch.DEFAULT_PORT)
            out["obs_break_seconds"] = float(out["obs_break_seconds"] or 0)
        except ValueError:
            raise ValueError("OBS port and seconds must be numbers.")
        if out["enabled"] and not out["client_id"]:
            raise ValueError("The chat bot needs the Twitch app's client ID.")
        if out["obs_break_scene"] and not out["obs_game_scene"]:
            raise ValueError("Name the game scene to switch back to.")
        return out

    def save(self) -> None:
        try:
            values = self._values()
        except ValueError as e:
            messagebox.showerror("JackPotts", str(e), parent=self.win)
            return
        twitch.save_config(values)
        self.close()

    def close(self) -> None:
        self.cancel.set()
        self.win.destroy()

    def login(self) -> None:
        client_id = self.vars["client_id"].get().strip()
        if not client_id:
            messagebox.showerror("JackPotts", "Fill in the Twitch app's client ID first.", parent=self.win)
            return
        twitch.save_config({"client_id": client_id})
        self.login_btn.state(["disabled"])
        self.login_text.set("Asking Twitch for a code…")
        self.login_result = None
        threading.Thread(target=self._login, args=(client_id,), daemon=True).start()
        self._watch_login()

    def _login(self, client_id: str) -> None:
        try:
            device = twitch.begin_login(client_id)
            self.login_result = ("code", f"Enter {device['user_code']} at {device['verification_uri']}")
            webbrowser.open(device["verification_uri"])
            token = twitch.finish_login(client_id, device, stop=self.cancel.is_set)
            self.login_result = ("done", f"Logged in as {token['login']}")
        except (twitch.LoginError, httpx.HTTPError, KeyError) as e:
            self.login_result = ("done", f"Login failed: {e}")

    def _watch_login(self) -> None:
        if self.cancel.is_set():
            return
        if self.login_result is not None:
            kind, text = self.login_result
            self.login_text.set(text)
            if kind == "done":
                self.login_btn.state(["!disabled"])
                return
        self.win.after(500, self._watch_login)


class StreamTab(tk.Frame):
    """The stream: a model playing the visible game. Pick the model and the run's save,
    start it, and watch the game, the totals and the latest games."""

    def __init__(self, master: tk.Misc, panel: "ControlPanel") -> None:
        super().__init__(master, bg=BG)
        self.panel = panel
        self.status: dict | None = None
        self.now: dict | None = None
        self.phase = "idle"
        self.launch: jobs.Launch | None = None
        self.was_active = False
        self._build(load_settings())

    def _build(self, s: dict) -> None:
        tip = self.panel._tip
        head = tk.Frame(self, bg=BG)
        head.pack(fill="x", padx=px(12))
        controls = ttk.Frame(head, style="Card.TFrame", padding=(px(12), px(8)))
        controls.pack(side="left", fill="y")
        sources = learning.model_sources()
        source = s["stream_source"] if s["stream_source"] in sources else (sources[0] if sources else "")
        self.vars = {
            "stream_source": tk.StringVar(value=source),
            "stream_checkpoint": tk.StringVar(value=s["stream_checkpoint"]),
            "stream_deck": tk.StringVar(value=s["stream_deck"]),
            "stream_stake": tk.StringVar(value=s["stream_stake"]),
            "stream_delay": tk.DoubleVar(value=s["stream_delay"]),
        }
        self.source_input = ttk.Combobox(controls, values=sources, state="readonly", width=18,
                                         textvariable=self.vars["stream_source"],
                                         postcommand=lambda: self.source_input.configure(
                                             values=learning.model_sources()))
        self.save_input = ttk.Combobox(controls, state="readonly", width=10,
                                       textvariable=self.vars["stream_checkpoint"],
                                       postcommand=lambda: self._sync_saves())
        fields = [
            ("MODEL", self.source_input),
            ("SAVE", self.save_input),
            ("DECK", ttk.Combobox(controls, values=DECKS, state="readonly", width=10,
                                  textvariable=self.vars["stream_deck"])),
            ("STAKE", ttk.Combobox(controls, values=STAKES, state="readonly", width=8,
                                   textvariable=self.vars["stream_stake"])),
            ("DELAY", ttk.Spinbox(controls, from_=0, to=10, increment=0.5, width=4,
                                  textvariable=self.vars["stream_delay"])),
        ]
        self.inputs = []
        for col, (label, widget) in enumerate(fields):
            ttk.Label(controls, text=label, style="Field.TLabel").grid(
                row=0, column=col, sticky="w", padx=(0, px(12)), pady=(0, px(3)))
            widget.grid(row=1, column=col, sticky="w", padx=(0, px(12)))
            self.inputs.append(widget)
        tip(self.save_input, "latest follows the run: the stream reads it again before each game")
        self.vars["stream_source"].trace_add("write", lambda *_: self._sync_saves())
        self._sync_saves()

        buttons = tk.Frame(head, bg=BG)
        buttons.pack(side="left", fill="y", padx=(px(12), 0))
        self.start_btn = ttk.Button(buttons, text="▶  Start", style="Start.TButton", width=8, command=self.start)
        self.start_btn.pack(side="left", fill="y")
        self.stop_btn = ttk.Button(buttons, text="■  Stop", style="Stop.TButton", command=self.stop)
        self.stop_btn.pack(side="left", fill="y", padx=(px(8), 0))
        tip(self.stop_btn, "Stop after the current move and close the game")
        twitch_btn = ttk.Button(buttons, text="Twitch", style="Icon.TButton",
                                command=lambda: TwitchDialog(self.panel))
        twitch_btn.pack(side="left", fill="y", padx=(px(8), 0))
        tip(twitch_btn, "Chat bot, OBS scenes and stream title; used by the next stream started")

        state = tk.Frame(self, bg=BG)
        state.pack(fill="x", before=head, padx=px(12), pady=(px(10), px(8)))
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

        game = tk.Frame(self, bg=CARD, padx=px(16), pady=px(12))
        game.pack(fill="x", padx=px(12), pady=(px(10), 0))
        self.game_title = tk.StringVar(value="—")
        self.game_line = tk.StringVar()
        self.game_sub = tk.StringVar()
        tk.Label(game, textvariable=self.game_title, bg=CARD, fg=GOLD, font=(FONT, 18, "bold"),
                 anchor="w").pack(anchor="w", fill="x")
        tk.Label(game, textvariable=self.game_line, bg=CARD, fg=TEXT, font=(FONT, 11),
                 anchor="w").pack(anchor="w", fill="x", pady=(px(2), 0))
        tk.Label(game, textvariable=self.game_sub, bg=CARD, fg=MUTED, font=(FONT, 9),
                 anchor="w").pack(anchor="w", fill="x", pady=(px(4), 0))
        self.score_bar = tk.Canvas(game, bg=CARD, height=px(4), highlightthickness=0, bd=0)
        self.score_bar.pack(fill="x", pady=(px(8), 0))

        totals = tk.Frame(self, bg=BG)
        totals.pack(fill="x", padx=px(12), pady=(px(10), 0))
        self.card_vals, self.card_labels = _stat_cards(totals, (
            ("games", "GAMES"), ("wins", "WINS"), ("rate", "WIN RATE"), ("divergences", "DIVERGENCES"),
            ("save", "PLAYING")), size=15)

        self.recent = RecentStream(self, self.panel.tooltip)
        self.recent.pack(fill="both", expand=True, padx=px(12), pady=(px(10), px(10)))

    def _sync_saves(self) -> None:
        source = self.vars["stream_source"].get()
        saves = learning.checkpoints(source) if source else []
        self.save_input.configure(values=saves)
        if self.vars["stream_checkpoint"].get() not in saves:
            self.vars["stream_checkpoint"].set(saves[0] if saves else "")

    # ── Actions ──

    def _settings(self) -> dict:
        try:
            settings = {k: v.get() for k, v in self.vars.items()}
            settings["stream_delay"] = float(settings["stream_delay"])
        except (tk.TclError, ValueError):
            raise ValueError("Delay must be a number of seconds.")
        if not settings["stream_source"] or not settings["stream_checkpoint"]:
            raise ValueError("Pick the model to play.")
        path, _ = learning.model_choice(settings["stream_source"], settings["stream_checkpoint"])
        if not path.exists():
            raise ValueError(f"{path} is missing.")
        if settings["stream_delay"] < 0:
            raise ValueError("Delay can't be negative.")
        return settings

    def start(self) -> None:
        if self.phase in jobs.LIVE:
            return
        try:
            settings = self._settings()
        except ValueError as e:
            messagebox.showerror("JackPotts", str(e), parent=self.panel.root)
            return
        if not self.panel._others_ok("stream"):
            return
        save_settings(settings)
        self._launched(jobs.stream().spawn(learning.stream_command(settings)))

    def _launched(self, proc: subprocess.Popen) -> None:
        self.launch = jobs.Launch(jobs.stream(), proc)
        self.refresh()

    def stop(self) -> None:
        if self.phase not in ("starting", "running"):
            return
        jobs.stream().ask("stop")
        self.refresh()

    # ── Refresh ──

    def refresh(self) -> None:
        status, now = learning.read_stream()
        if self.launch is not None:
            status = self.launch.shown()
        phase = status["phase"] if status is not None else "idle"
        self.status, self.now, self.phase = status, now if phase != "idle" else None, phase
        self._notify()

        active = phase in jobs.LIVE
        if active and status and status.get("model"):
            source, save = learning.choice_of(status["model"])
            for key, value in (("stream_source", source), ("stream_checkpoint", save),
                               ("stream_deck", status.get("deck")), ("stream_stake", status.get("stake")),
                               ("stream_delay", status.get("delay"))):
                if value is not None and str(self.vars[key].get()) != str(value):
                    self.vars[key].set(value)
        for w in self.inputs:
            w.state(["disabled"] if active else ["!disabled"])
        if not active:
            self.source_input.state(["readonly"])
            sources = learning.model_sources()
            if list(self.source_input.cget("values")) != sources:
                self.source_input.configure(values=sources)
        self.start_btn.state(["disabled"] if active else ["!disabled"])
        self.stop_btn.state(["!disabled"] if phase in ("starting", "running") else ["disabled"])
        self.dot.configure(fg=JOB_COLOURS.get(phase, MUTED))
        self.state_text.set("Stream off" if phase == "idle" else f"Stream {phase}")
        self.note.set(self._note(status or {}, now or {}))
        self._fill_game(now if active or phase in ("stopped", "failed") else None)

    def _notify(self) -> None:
        """Once, when a stream ends on its own with an error. Divergences and stops the
        panel asked for are on the tab, not in notifications."""
        active = self.phase in jobs.LIVE
        if self.was_active and self.phase == "failed":
            self.panel.tray.notify("Stream failed", (self.status or {}).get("error") or "")
        self.was_active = active

    def _note(self, status: dict, now: dict) -> str:
        phase = self.phase
        if phase == "idle":
            return "Pick the model and its save, then Start. The game opens in its own window."
        if phase == "starting":
            return "Opening the game…"
        if phase == "running":
            line = (f"Playing {now.get('checkpoint') or '…'}  ·  {status.get('deck', '')} deck, "
                    f"{status.get('stake', '')} stake  ·  {status.get('delay', 0):g}s a move")
            chat = jobs.read_json(jobs.stream().file("twitch.json"))
            if chat and chat.get("updated", 0) >= status.get("started", 0):
                line += f"  ·  chat {chat.get('chat', 'off')}"
                if chat.get("error"):
                    line += f": {chat['error']}"
            return line
        if phase == "stopping":
            return "Stopping after this move, then closing the game."
        if phase == "failed":
            return status.get("error") or "Failed."
        return status.get("note", "Stopped.").capitalize()

    def _fill_game(self, now: dict | None) -> None:
        self.score_bar.delete("all")
        game = (now or {}).get("game") or {}
        if not game:
            self.game_title.set("No game")
            self.game_line.set("")
            self.game_sub.set("")
            _fill_cards(self.card_vals, self.card_labels, {})
            self.recent.update_games([])
            return
        # The game shown is one past those counted unless it is the last one counted.
        last = (now.get("recent") or [{}])[0]
        counted = last.get("seed") == game.get("seed") and last.get("outcome") != "stopped"
        number = now.get("games", 0) + (0 if counted else 1)
        ante = f"Ante {game.get('ante', '?')}" + (" (won, endless)" if game.get("won") else "")
        self.game_title.set(f"Game {number}   ·   {ante}   ·   Round {game.get('round', '?')}")
        blind = game.get("blind") or 0
        line = f"${game.get('money', 0)}"
        if blind:
            line += f"   ·   {game.get('chips', 0):,} / {blind:,} chips"
        line += f"   ·   {game.get('hands', 0)} hands, {game.get('discards', 0)} discards"
        self.game_line.set(line)
        self.game_sub.set(f"seed {game.get('seed', '')}   ·   last: {game.get('last') or '—'}")
        ControlPanel._bar(self.score_bar, game.get("chips", 0) / blind if blind else 0)
        games, wins = now.get("games", 0), now.get("wins", 0)
        shown = {"games": f"{games:,}", "wins": f"{wins:,}", "divergences": f"{now.get('divergences', 0):,}",
                 "save": now.get("checkpoint") or "—"}
        if games:
            shown["rate"] = pct(wins / games)
        _fill_cards(self.card_vals, self.card_labels, shown)
        self.recent.update_games(now.get("recent", []))

    def mini_line(self) -> tuple[str, str]:
        if self.phase == "idle":
            return DIM, "Stream off"
        now = self.now or {}
        game = now.get("game") or {}
        text = f"Stream {self.phase}"
        if game:
            text += f"   ante {game.get('ante', '?')}{' endless' if game.get('won') else ''}   {now.get('wins', 0)} / {now.get('games', 0)} won"
        return JOB_COLOURS.get(self.phase, MUTED), text


class ControlPanel:
    def __init__(self, root: tk.Tk) -> None:
        global _scale
        _scale = root.winfo_fpixels("1i") / 96
        self.root = root
        self.compact = False
        self.full_geometry = f"{px(1180)}x{px(740)}"
        self.tab = "train"
        root.title("JackPotts")
        root.configure(bg=BG)
        root.minsize(px(FULL_MIN[0]), px(FULL_MIN[1]))
        root.geometry(self.full_geometry)
        self._style()
        self.tooltip = Tooltip(root)
        self._build()
        self.tray = TrayIcon(on_open=self.show, on_quit=self.quit)
        root.protocol("WM_DELETE_WINDOW", root.withdraw)
        self.refresh()

    def show(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def quit(self) -> None:
        self.tray.close()
        self.root.destroy()

    # ── Layout ──

    def _style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, fieldbackground=BG,
                        bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, font=(FONT, 10))
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)
        style.configure("Field.TLabel", background=CARD, foreground=MUTED, font=(FONT, 8, "bold"))
        style.configure("Hint.TLabel", foreground=DIM, font=(FONT, 9))
        style.configure("Card.TCheckbutton", background=CARD, foreground=TEXT,
                        indicatorbackground=BG, indicatorforeground=GOLD, focuscolor=CARD,
                        indicatorsize=px(16), padding=(0, px(3)))
        style.map("Card.TCheckbutton", background=[("active", CARD)],
                  indicatorbackground=[("disabled", CARD)], indicatorforeground=[("disabled", DIM)])
        style.configure("TSpinbox", arrowcolor=TEXT, foreground=TEXT, fieldbackground=BG,
                        background=CARD, arrowsize=px(11))
        style.map("TSpinbox", foreground=[("disabled", DIM)], fieldbackground=[("disabled", CARD)],
                  arrowcolor=[("disabled", DIM)])
        style.configure("TEntry", foreground=TEXT, fieldbackground=BG, insertcolor=TEXT)
        style.map("TEntry", foreground=[("disabled", DIM)], fieldbackground=[("disabled", CARD)])
        style.configure("TCombobox", arrowcolor=TEXT, foreground=TEXT, background=CARD)
        style.map("TCombobox", fieldbackground=[("disabled", CARD), ("readonly", BG)],
                  foreground=[("disabled", DIM), ("readonly", TEXT)], arrowcolor=[("disabled", DIM)])
        style.configure("TButton", background=CARD, foreground=TEXT, padding=(px(12), px(6)),
                        borderwidth=1, focusthickness=0, focuscolor=CARD)
        style.map("TButton", background=[("disabled", BG), ("active", CARD_HOVER)],
                  foreground=[("disabled", DIM)], bordercolor=[("disabled", BORDER)])
        style.configure("Start.TButton", foreground=BG, background=GREEN, bordercolor=GREEN,
                        font=(FONT, 10, "bold"))
        style.map("Start.TButton", background=[("disabled", CARD), ("active", "#5cbf60")],
                  foreground=[("disabled", DIM)], bordercolor=[("disabled", BORDER)])
        style.configure("Stop.TButton", foreground=RED, bordercolor=RED, font=(FONT, 10, "bold"))
        style.map("Stop.TButton", bordercolor=[("disabled", BORDER)])
        style.configure("Icon.TButton", padding=(px(8), px(6)), font=(FONT, 11))
        style.configure("IconStart.TButton", padding=(px(8), px(6)), font=(FONT, 11), foreground=GREEN)
        style.configure("IconStop.TButton", padding=(px(8), px(6)), font=(FONT, 11), foreground=RED)
        self.root.option_add("*TCombobox*Listbox.background", CARD)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", BORDER)

    def _build(self) -> None:
        self.strip = tk.Frame(self.root, bg=BORDER, height=px(3))
        self.strip.pack(fill="x", side="top")
        self.full = ttk.Frame(self.root)
        self.full.pack(fill="both", expand=True)
        header = tk.Frame(self.full, bg=BG)
        header.pack(fill="x", padx=px(12), pady=(px(8), 0))
        self._build_tabs(header)
        links = tk.Frame(header, bg=BG)
        links.pack(side="right", fill="y")
        for text, tip, cmd in (("⤡", "Compact", self.toggle_compact),
                               ("☰", "Logs folder", lambda: os.startfile(LOG_DIR)),
                               ("↗", "Dashboard", lambda: webbrowser.open(DASHBOARD_URL))):
            b = ttk.Button(links, text=text, style="Icon.TButton", width=2, command=cmd)
            b.pack(side="right", fill="y", padx=(px(6), 0))
            self._tip(b, tip)
        tk.Frame(self.full, bg=BORDER, height=1).pack(fill="x", padx=px(12))
        pages = tk.Frame(self.full, bg=BG)
        pages.pack(fill="both", expand=True)
        self.train = TrainTab(pages, self)
        self.stream = StreamTab(pages, self)
        self.pages = {"train": self.train, "stream": self.stream}
        self.show_tab("train")
        self.mini = ttk.Frame(self.root)
        self._build_mini(self.mini)

    def _build_tabs(self, header: tk.Frame) -> None:
        self.tab_widgets = {}
        for key, text, size in (("train", "Train", 12), ("stream", "Stream", 12)):
            tab = tk.Frame(header, bg=BG, cursor="hand2")
            tab.pack(side="left", padx=(0, px(22)))
            row = tk.Frame(tab, bg=BG)
            row.pack(pady=(px(4), px(5)))
            dot = tk.Label(row, text="●", bg=BG, fg=DIM, font=(FONT, 9))
            dot.pack(side="left", padx=(0, px(6)))
            label = tk.Label(row, text=text, bg=BG, fg=MUTED, font=(FONT, size, "bold"))
            label.pack(side="left")
            line = tk.Frame(tab, bg=BG, height=px(3))
            line.pack(fill="x")
            for w in (tab, row, dot, label):
                w.bind("<Button-1>", lambda _e, k=key: self.show_tab(k))
            self.tab_widgets[key] = (label, dot, line)

    def show_tab(self, key: str) -> None:
        self.tab = key
        for name, page in self.pages.items():
            if name == key:
                page.pack(fill="both", expand=True)
            else:
                page.pack_forget()
        for name, (label, _dot, line) in self.tab_widgets.items():
            label.configure(fg=TEXT if name == key else MUTED)
            line.configure(bg=GOLD if name == key else BG)
        self.tooltip.hide()
        if hasattr(self, "tray"):
            self.refresh(reschedule=False)

    def _build_mini(self, parent: ttk.Frame) -> None:
        head = tk.Frame(parent, bg=BG)
        head.pack(fill="x", padx=px(10), pady=(px(8), px(2)))
        tk.Label(head, text="JackPotts", bg=BG, fg=GOLD, font=(FONT, 12, "bold")).pack(side="left")
        expand = ttk.Button(head, text="⤢", style="Icon.TButton", width=2, command=self.toggle_compact)
        expand.pack(side="right")
        self._tip(expand, "Full view")
        self.mini_lines = []
        for _ in range(2):
            row = tk.Frame(parent, bg=BG)
            row.pack(fill="x", padx=px(10))
            dot = tk.Label(row, text="●", bg=BG, fg=DIM, font=(FONT, 9))
            dot.pack(side="left")
            text = tk.StringVar()
            tk.Label(row, textvariable=text, bg=BG, fg=TEXT, font=(FONT, 10), anchor="w").pack(
                side="left", padx=(px(6), 0))
            self.mini_lines.append((dot, text))

    def _tip(self, widget: tk.Widget, text) -> None:
        """Hover text for a widget; text may be a function, for tips that follow the panel's state."""
        widget.bind("<Enter>", lambda e: self.tooltip.show(text() if callable(text) else text,
                                                           e.x_root, e.y_root))
        widget.bind("<Leave>", lambda e: self.tooltip.hide())

    def toggle_compact(self) -> None:
        self.compact = not self.compact
        self.tooltip.hide()
        if self.compact:
            self.full_geometry = self.root.geometry()
            self.full.pack_forget()
            self.mini.pack(fill="both", expand=True)
            self.root.minsize(px(380), px(120))
            self.root.geometry(f"{px(440)}x{px(124)}")
            self.root.attributes("-topmost", True)
        else:
            self.mini.pack_forget()
            self.full.pack(fill="both", expand=True)
            self.root.attributes("-topmost", False)
            self.root.minsize(px(FULL_MIN[0]), px(FULL_MIN[1]))
            self.root.geometry(self.full_geometry)
        self.refresh(reschedule=False)

    # ── Actions ──

    def _others_ok(self, starting: str) -> bool:
        """Ask before starting a job ("learning run" or "stream") beside each other one
        already playing: they share the CPU, so each is slower. False on a no."""
        others = []
        if self.train.playing:
            others.append(f"Learning run {sorted(self.train.playing)[0]}")
        if starting != "stream" and self.stream.phase in jobs.LIVE:
            others.append("The stream")
        return all(self._overlap_ok(other) for other in others)

    def _overlap_ok(self, other: str) -> bool:
        return messagebox.askyesno("JackPotts", f"{other} is running; both will be slower. Start anyway?",
                                   parent=self.root)

    # ── Refresh ──

    def refresh(self, reschedule: bool = True) -> None:
        self.train.refresh()
        self.stream.refresh()
        self._fill_header()

        if reschedule:
            self.root.after(REFRESH_MS, self.refresh)

    @staticmethod
    def _bar(canvas: tk.Canvas, frac: float) -> None:
        canvas.update_idletasks()
        w, h = canvas.winfo_width(), px(4)
        canvas.create_rectangle(0, 0, w, h, fill=BORDER, width=0)
        if frac > 0:
            canvas.create_rectangle(0, 0, max(px(2), int(w * min(frac, 1))), h, fill=GOLD, width=0)

    def _fill_header(self) -> None:
        """Each tab's dot, the strip in the shown tab's colour, and the compact view."""
        colours = {
            "train": self.train.mini_line()[0],
            "stream": self.stream.mini_line()[0],
        }
        for key, (_label, dot, _line) in self.tab_widgets.items():
            dot.configure(fg=colours[key])
        shown = colours[self.tab]
        self.strip.configure(bg=shown if shown != DIM else BORDER)
        if not self.compact:
            return
        for (dot, text), (colour, line) in zip(self.mini_lines,
                                               (self.train.mini_line(), self.stream.mini_line())):
            dot.configure(fg=colour)
            text.set(line)


def main() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    if show_running_panel():
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    root.iconbitmap(default=str(ICON_FILE))
    ControlPanel(root)
    LearningUploader().start()
    root.mainloop()


if __name__ == "__main__":
    main()
