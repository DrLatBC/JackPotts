"""The control panel's window: the header and its tabs, the compact view, the refresh
loop and ``main``. The tabs are in ``train_tab`` and ``stream_tab``."""

from __future__ import annotations

import ctypes
import os
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk

from balatro_bot import jobs
from balatro_bot.config import LOG_DIR
from balatro_bot.gui import theme
from balatro_bot.gui.stream_tab import StreamTab
from balatro_bot.gui.theme import (
    BG, BORDER, CARD, CARD_HOVER, DIM, FONT, GOLD, GREEN, MUTED, RED, TEXT, px)
from balatro_bot.gui.train_tab import TrainTab
from balatro_bot.gui.tray import ICON_FILE, TrayIcon, show_running_panel
from balatro_bot.gui.widgets import Tooltip
from balatro_bot.learning_sync import Uploader as LearningUploader

# Without its own app ID, Windows groups the window under pythonw.exe and shows Python's icon.
APP_ID = "DrLatBC.JackPotts.ControlPanel"
DASHBOARD_URL = "https://jackpotts.drlat.dev/training"
REFRESH_MS = 2000

FULL_MIN = (1060, 660)  # the full view's smallest size, at 96 dpi


class ControlPanel:
    def __init__(self, root: tk.Tk) -> None:
        theme.set_scale(root.winfo_fpixels("1i") / 96)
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
