"""The Stream tab: a model playing the visible game, and the Twitch settings."""

from __future__ import annotations

import subprocess
import threading
import tkinter as tk
import webbrowser
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING

import httpx

from balatro_bot import jobs, learning, twitch
from balatro_bot.gui.settings import load_settings, save_settings
from balatro_bot.gui.theme import (
    BG, BORDER, CARD, DIM, FONT, GOLD, GREEN, JOB_COLOURS, MUTED, RED, TEXT, YELLOW, px)
from balatro_bot.gui.widgets import Tooltip, bar, fill_cards, stat_cards
from balatro_bot.train_options import DECKS, STAKES
from balatro_bot.train_view import pct

if TYPE_CHECKING:
    from balatro_bot.gui.app import ControlPanel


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
        self.card_vals, self.card_labels = stat_cards(totals, (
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
            fill_cards(self.card_vals, self.card_labels, {})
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
        bar(self.score_bar, game.get("chips", 0) / blind if blind else 0)
        games, wins = now.get("games", 0), now.get("wins", 0)
        shown = {"games": f"{games:,}", "wins": f"{wins:,}", "divergences": f"{now.get('divergences', 0):,}",
                 "save": now.get("checkpoint") or "—"}
        if games:
            shown["rate"] = pct(wins / games)
        fill_cards(self.card_vals, self.card_labels, shown)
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
