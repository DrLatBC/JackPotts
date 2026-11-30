"""Twitch bot for the stream: answers chat commands and posts each run's end, switches
OBS to a between-runs scene when a run ends, and keeps the stream title current. It
only reads the stream's files (``now.json``, ``games.jsonl``); nothing it does reaches
the game.

``balatro_bot.stream`` runs it on a thread while a stream runs, when the control panel's
Twitch settings have it on. Settings are ``bot_log/twitch/config.json`` (the panel writes
it) and the login ``bot_log/twitch/token.json`` (a device-code login the panel starts).
It writes ``twitch.json`` (what is connected) and ``twitch.log`` into the stream's folder.

    .venv\\Scripts\\python.exe -m balatro_bot.twitch    # the bot alone, against the stream's files
"""

from __future__ import annotations

import json
import socket
import ssl
import threading
import time
from pathlib import Path

import httpx

from balatro_bot import jobs
from balatro_bot.config import LOG_DIR
from balatro_bot.obs import DEFAULT_PORT, Obs, ObsError

FOLDER = LOG_DIR / "twitch"
CONFIG = FOLDER / "config.json"
TOKEN = FOLDER / "token.json"
DEFAULTS = {"enabled": False, "client_id": "", "title": "", "obs_port": DEFAULT_PORT,
            "obs_password": "", "obs_game_scene": "", "obs_break_scene": "", "obs_break_seconds": 10}

ID = "https://id.twitch.tv/oauth2"
HELIX = "https://api.twitch.tv/helix"
SCOPES = "chat:read chat:edit channel:manage:broadcast"
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
TITLE_MAX = 140
COOLDOWN = 10.0
RETRY_MIN, RETRY_MAX = 5.0, 300.0
SHOWN = 0.05  # the overlay's floor for listing an option the model weighed


def load_config() -> dict:
    return {**DEFAULTS, **(jobs.read_json(CONFIG) or {})}


def save_config(changes: dict) -> None:
    jobs.write_json(CONFIG, {**load_config(), **changes})


def enabled() -> bool:
    config = load_config()
    return bool(config["enabled"] and config["client_id"])


# ── Login ──

class LoginError(Exception):
    pass


def _message(r: httpx.Response) -> str:
    try:
        return str(r.json().get("message") or r.status_code)
    except ValueError:
        return r.text[:200] or str(r.status_code)


def validate(access: str) -> dict | None:
    r = httpx.get(f"{ID}/validate", headers={"Authorization": f"OAuth {access}"}, timeout=10)
    return r.json() if r.status_code == 200 else None


def _keep(answer: dict) -> dict:
    who = validate(answer["access_token"])
    if who is None:
        raise LoginError("Twitch did not accept its own new token")
    token = {"access_token": answer["access_token"], "refresh_token": answer.get("refresh_token", ""),
             "login": who["login"], "user_id": who["user_id"]}
    jobs.write_json(TOKEN, token)
    return token


def begin_login(client_id: str) -> dict:
    """A device code: show ``user_code`` and send the user to ``verification_uri``."""
    r = httpx.post(f"{ID}/device", data={"client_id": client_id, "scopes": SCOPES}, timeout=10)
    if r.status_code != 200:
        raise LoginError(_message(r))
    return r.json()


def finish_login(client_id: str, device: dict, stop=lambda: False, sleep=time.sleep) -> dict:
    """Waits for the user to approve the device code, then keeps the token."""
    interval = float(device.get("interval", 5))
    deadline = time.time() + float(device.get("expires_in", 1800))
    while time.time() < deadline:
        if stop():
            raise LoginError("login cancelled")
        sleep(interval)
        r = httpx.post(f"{ID}/token", timeout=10, data={
            "client_id": client_id, "scopes": SCOPES, "device_code": device["device_code"],
            "grant_type": DEVICE_GRANT})
        if r.status_code == 200:
            return _keep(r.json())
        message = _message(r)
        if message == "slow_down":
            interval += 5
        elif message != "authorization_pending":
            raise LoginError(message)
    raise LoginError("the login code expired")


def refresh(client_id: str, token: dict) -> dict:
    r = httpx.post(f"{ID}/token", timeout=10, data={
        "client_id": client_id, "grant_type": "refresh_token", "refresh_token": token.get("refresh_token", "")})
    if r.status_code != 200:
        raise LoginError(f"the Twitch login has lapsed ({_message(r)}): log in again from the panel")
    return _keep(r.json())


def session(client_id: str) -> dict:
    """The kept token, refreshed if Twitch no longer accepts it."""
    token = jobs.read_json(TOKEN)
    if not token:
        raise LoginError("not logged in to Twitch: log in from the panel's Twitch settings")
    if validate(token["access_token"]) is not None:
        return token
    return refresh(client_id, token)


def logged_in_as() -> str:
    return (jobs.read_json(TOKEN) or {}).get("login", "")


def set_title(client_id: str, token: dict, title: str) -> None:
    r = httpx.patch(f"{HELIX}/channels", params={"broadcaster_id": token["user_id"]}, timeout=10,
                    headers={"Authorization": f"Bearer {token['access_token']}", "Client-Id": client_id},
                    json={"title": title[:TITLE_MAX]})
    if r.status_code != 204:
        raise LoginError(f"title not changed: {_message(r)}")


# ── Chat ──

class AuthFailed(Exception):
    pass


def parse(line: str) -> tuple[str, str, str]:
    """An IRC line as (command, who, text): ``("PRIVMSG", "viewer", "!run")``,
    ``("PING", "", "tmi.twitch.tv")``."""
    prefix = ""
    if line.startswith(":"):
        prefix, _, line = line[1:].partition(" ")
    head, _, text = line.partition(" :")
    command = head.split(" ")[0]
    return command, prefix.split("!")[0], text


class Chat:
    """Twitch chat over IRC (TLS). ``read`` waits up to a second."""

    HOST, PORT = "irc.chat.twitch.tv", 6697
    QUIET = 360.0  # Twitch pings every five minutes or so; longer means the line is dead

    def __init__(self, login: str, access: str, channel: str) -> None:
        self.login, self.access, self.channel = login.lower(), access, channel.lower()
        self.sock: ssl.SSLSocket | None = None
        self.buf = b""
        self.heard = 0.0

    def open(self) -> None:
        raw = socket.create_connection((self.HOST, self.PORT), timeout=15)
        self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=self.HOST)
        self._send(f"PASS oauth:{self.access}")
        self._send(f"NICK {self.login}")
        self._send(f"JOIN #{self.channel}")
        self.sock.settimeout(1.0)
        self.heard = time.time()

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None

    def _send(self, line: str) -> None:
        self.sock.sendall((line.replace("\r", " ").replace("\n", " ") + "\r\n").encode("utf-8"))

    def say(self, text: str) -> None:
        self._send(f"PRIVMSG #{self.channel} :{text}")

    def read(self) -> list[tuple[str, str]]:
        """The chat messages that arrived, as (who, text)."""
        try:
            data = self.sock.recv(4096)
        except (socket.timeout, ssl.SSLWantReadError):
            data = None
        if data == b"":
            raise ConnectionError("Twitch closed the chat connection")
        if data is None:
            if time.time() - self.heard > self.QUIET:
                raise ConnectionError("chat went quiet")
            return []
        self.heard = time.time()
        self.buf += data
        *lines, self.buf = self.buf.split(b"\r\n")
        out = []
        for raw in lines:
            command, who, text = parse(raw.decode("utf-8", "replace"))
            if command == "PING":
                self._send(f"PONG :{text}")
            elif command == "NOTICE" and ("authentication failed" in text or "formatted auth" in text):
                raise AuthFailed(text)
            elif command == "PRIVMSG":
                out.append((who, text))
        return out


# ── What the bot says ──

PHASES = {"selecting_hand": "playing", "blind_select": "picking a blind", "shop": "in the shop",
          "pack_opening": "opening a pack", "round_eval": "cashing out", "game_over": "game over"}


def _card(c: dict) -> str:
    if "name" in c:
        return c["name"]
    return f"{c.get('rank', '?')}{c.get('suit', '')}"


def option_text(o: dict) -> str:
    """A weighed move in words: ``Play Two Pair (K♥ K♠ 3♦ 3♣)``, ``Buy Gros Michel``."""
    parts = [o.get("move", "?")]
    if o.get("hand"):
        parts.append(o["hand"])
    if o.get("item"):
        parts.append(_card(o["item"]))
    if o.get("cards"):
        parts.append("(" + " ".join(_card(c) for c in o["cards"]) + ")")
    return " ".join(parts)


def run_line(now: dict | None) -> str:
    g = (now or {}).get("game") or {}
    if not g.get("seed") or "ante" not in g:
        return "No run going right now."
    where = PHASES.get(g.get("phase", ""), g.get("phase", ""))
    line = f"Ante {g['ante']}, round {g.get('round', '?')}, {where}."
    if g.get("phase") == "selecting_hand" and g.get("blind"):
        line += (f" {g.get('blind title') or 'Blind'}: {g.get('chips', 0):,} of {g['blind']:,},"
                 f" {g.get('hands', 0)} hands and {g.get('discards', 0)} discards left.")
    line += f" ${g.get('money', 0)}. Seed {g['seed']}, {g.get('deck', '?')} deck, {g.get('stake', '?')} stake."
    if g.get("won"):
        line += " Already won, playing on in endless."
    return line


def why_line(now: dict | None) -> str:
    options = ((now or {}).get("game") or {}).get("considering") or []
    shown = [o for i, o in enumerate(options) if i == 0 or o.get("p", 0) >= SHOWN][:3]
    if not shown:
        return "Nothing weighed yet."
    return "Weighing: " + ", ".join(f"{option_text(o)} {round(o.get('p', 0) * 100)}%" for o in shown)


def record_line(now: dict | None) -> str:
    now = now or {}
    games, wins = now.get("games", 0), now.get("wins", 0)
    if not games:
        return "No runs finished this stream yet."
    line = f"This stream: {wins} wins in {games} runs ({wins / games:.0%})"
    if now.get("mean ante") is not None:
        line += f", mean ante {now['mean ante']}"
    return line + "."


def best_line(games: list[dict]) -> str:
    won = [g for g in games if g.get("outcome") == "won"]
    if won:
        best = max(won, key=lambda g: g.get("endless ante") or 0)
        return (f"{len(won)} wins on stream so far. Furthest: endless ante {best.get('endless ante', '?')}"
                f" (seed {best.get('seed', '?')}).")
    ended = [g for g in games if g.get("ante")]
    if not ended:
        return "No runs on record yet."
    best = max(ended, key=lambda g: g["ante"])
    return f"No wins yet. Furthest: ante {best['ante']} (seed {best.get('seed', '?')})."


def model_line(now: dict | None) -> str:
    now = now or {}
    if not now.get("checkpoint"):
        return "No model playing right now."
    run = Path(now.get("model", "")).parent.name
    return f"Playing save {now['checkpoint']}" + (f" of run {run}." if run else ".")


COMMANDS = {"!run": "where the run is", "!why": "what the model is weighing",
            "!record": "this stream's wins", "!best": "the best runs", "!model": "which save is playing"}


def commands_line() -> str:
    return "Commands: " + ", ".join(COMMANDS) + "."


def won_line(game: dict) -> str:
    return (f"Run won! Seed {game.get('seed', '?')}, {game.get('deck', '?')} deck, beaten in"
            f" {game.get('round', '?')} rounds. Playing on into endless.")


def ended_line(result: dict, blind: str) -> str | None:
    """The chat line for a finished run, or None for one that ended on an error."""
    if result.get("outcome") == "won":
        if result.get("endless cut"):
            return None
        return f"Endless over at ante {result.get('endless ante', '?')} (seed {result.get('seed', '?')})."
    if result.get("outcome") == "lost":
        to = f" to {blind}" if blind else ""
        return (f"Run over: lost{to} at ante {result.get('ante', '?')}, round {result.get('round', '?')}"
                f" (seed {result.get('seed', '?')}).")
    return None


class _Blank(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def title_text(template: str, now: dict | None) -> str:
    """The stream title from its template: ``{games}``, ``{wins}``, ``{rate}``, ``{model}``."""
    now = now or {}
    games, wins = now.get("games", 0), now.get("wins", 0)
    facts = {"games": games, "wins": wins, "rate": f"{wins / games:.0%}" if games else "0%",
             "model": now.get("checkpoint", "")}
    return template.format_map(_Blank(facts)).strip()[:TITLE_MAX]


def read_games(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


# ── Watching the stream ──

class Watcher:
    """Turns the stream's files into events: ``("won", game)`` when a run wins, and
    ``("ended", result, blind)`` for each run written to games.jsonl after the watcher
    started, with the blind it was last seen on."""

    def __init__(self, folder: Path) -> None:
        self.now_path, self.games_path = folder / "now.json", folder / "games.jsonl"
        try:
            self.offset = self.games_path.stat().st_size
        except OSError:
            self.offset = 0
        self.blinds: dict[str, str] = {}
        game = (jobs.read_json(self.now_path) or {}).get("game") or {}
        self.won_seen = {game["seed"]} if game.get("won") and game.get("seed") else set()

    def _new_results(self) -> list[dict]:
        try:
            with self.games_path.open("rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return []
        end = data.rfind(b"\n") + 1  # a line still being written waits for the next poll
        self.offset += end
        out = []
        for line in data[:end].splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def poll(self) -> tuple[dict | None, list[tuple]]:
        now = jobs.read_json(self.now_path)
        game = (now or {}).get("game") or {}
        seed = game.get("seed")
        events: list[tuple] = []
        if seed and game.get("blind title"):
            self.blinds[seed] = game["blind title"]
        if seed and game.get("won") and seed not in self.won_seen:
            self.won_seen.add(seed)
            events.append(("won", game))
        for result in self._new_results():
            events.append(("ended", result, self.blinds.pop(result.get("seed", ""), "")))
        return now, events


class Bot:
    """What the bot does, apart from the connections: chat replies, run lines, the
    between-runs scene and the title. ``say``, ``scene`` and ``title`` are the outside
    world; each may raise, and the bot carries on without it."""

    def __init__(self, folder: Path, config: dict, say, scene=None, title=None, log=print,
                 clock=time.time) -> None:
        self.folder, self.config = folder, config
        self.say, self.scene, self.title, self.log, self.clock = say, scene, title, log, clock
        self.used: dict[str, float] = {}
        self.back_at: float | None = None
        self.last_title = ""

    def reply(self, text: str, now: dict | None) -> str | None:
        word = text.strip().split(" ")[0].lower() if text.strip() else ""
        if word not in COMMANDS and word not in ("!commands", "!help"):
            return None
        if self.clock() - self.used.get(word, -COOLDOWN) < COOLDOWN:
            return None
        self.used[word] = self.clock()
        if word == "!run":
            return run_line(now)
        if word == "!why":
            return why_line(now)
        if word == "!record":
            return record_line(now)
        if word == "!best":
            return best_line(read_games(self.folder / "games.jsonl"))
        if word == "!model":
            return model_line(now)
        return commands_line()

    def _try(self, what: str, fn, *args) -> bool:
        try:
            fn(*args)
            return True
        except (OSError, httpx.HTTPError, LoginError, ObsError, ConnectionError) as e:
            self.log(f"{what} failed: {e}")
            return False

    def react(self, now: dict | None, events: list[tuple]) -> None:
        for event in events:
            if event[0] == "won":
                self._try("chat", self.say, won_line(event[1]))
                continue
            _, result, blind = event
            line = ended_line(result, blind)
            if line:
                self._try("chat", self.say, line)
            if self.scene and self.config["obs_break_scene"] and self.config["obs_game_scene"]:
                if self._try("OBS", self.scene, self.config["obs_break_scene"]):
                    self.back_at = self.clock() + float(self.config["obs_break_seconds"])
            if self.title and self.config["title"]:
                text = title_text(self.config["title"], now)
                if text and text != self.last_title and self._try("title", self.title, text):
                    self.last_title = text
        if self.back_at is not None and self.clock() >= self.back_at:
            self.back_at = None
            self._try("OBS", self.scene, self.config["obs_game_scene"])


# ── The loop ──

class Log:
    def __init__(self, folder: Path) -> None:
        self.path = folder / "twitch.log"
        self.status_path = folder / "twitch.json"
        self.status = {"chat": "starting", "obs": "off", "error": ""}

    def __call__(self, line: str) -> None:
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
        except OSError:
            pass

    def report(self, **changes) -> None:
        self.status.update(changes, updated=time.time())
        try:
            jobs.write_json(self.status_path, self.status)
        except OSError:
            pass


def run(folder: Path, stop: threading.Event, config: dict | None = None) -> None:
    """The bot until ``stop`` is set. Chat that drops is joined again with a growing
    wait; the run lines, scene and title carry on meanwhile."""
    config = config or load_config()
    client_id = config["client_id"]
    log = Log(folder)
    chat: Chat | None = None
    token: dict | None = None
    retry_at, wait = 0.0, RETRY_MIN

    def say(text: str) -> None:
        if chat is None:
            raise ConnectionError("not in chat")
        chat.say(text)

    def title(text: str) -> None:
        if token is None:
            raise LoginError("not logged in")
        set_title(client_id, token, text)

    obs = None
    if config["obs_break_scene"] and config["obs_game_scene"]:
        obs = Obs(int(config["obs_port"]), config["obs_password"])
        log.report(obs=f"{config['obs_game_scene']} / {config['obs_break_scene']}")
    bot = Bot(folder, config, say, obs.scene if obs else None, title, log)
    watcher = Watcher(folder)
    log("started")
    try:
        while not stop.is_set():
            if chat is None and time.time() >= retry_at:
                try:
                    token = session(client_id)
                    chat = Chat(token["login"], token["access_token"], token["login"])
                    chat.open()
                    log(f"in chat as {token['login']}")
                    log.report(chat=f"#{token['login']}", error="")
                    wait = RETRY_MIN
                except (OSError, httpx.HTTPError, LoginError) as e:
                    if chat is not None:
                        chat.close()
                    chat = None
                    log(f"chat: {e}")
                    log.report(chat="off", error=str(e))
                    retry_at, wait = time.time() + wait, min(wait * 2, RETRY_MAX)
            if chat is not None:
                try:
                    now = jobs.read_json(folder / "now.json")
                    for who, text in chat.read():
                        answer = bot.reply(text, now)
                        if answer:
                            chat.say(answer)
                except (OSError, ConnectionError, AuthFailed) as e:
                    chat.close()
                    chat = None
                    log(f"chat dropped: {e}")
                    log.report(chat="off", error=str(e))
                    retry_at = time.time() + wait
            else:
                stop.wait(1.0)
            bot.react(*watcher.poll())
    except Exception as e:  # the stream plays on without its bot
        log(f"bot ended: {type(e).__name__}: {e}")
        log.report(error=f"{type(e).__name__}: {e}")
        raise
    finally:
        if chat is not None:
            chat.close()
        if obs is not None:
            obs.close()
        log("stopped")
        log.report(chat="off", obs="off")


def start(folder: Path) -> tuple[threading.Thread, threading.Event]:
    stop = threading.Event()
    thread = threading.Thread(target=run, args=(folder, stop), name="twitch", daemon=True)
    thread.start()
    return thread, stop


def main() -> int:
    stop = threading.Event()
    try:
        run(jobs.stream().folder, stop)
    except KeyboardInterrupt:
        stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
