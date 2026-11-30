"""Twitch bot: chat lines, run events from the stream's files, OBS and the login."""

import json
import socket

import httpx
import pytest
import websocket

from balatro_bot import obs, twitch


def write_now(folder, **game):
    body = {"checkpoint": "u00007 (update 7)", "model": "C:/x/rl/data/ppo/night5/u00007.pt",
            "games": 4, "wins": 1, "mean ante": 5.25, "game": game}
    (folder / "now.json").write_text(json.dumps(body))


def add_games(folder, *results):
    with (folder / "games.jsonl").open("a") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")


PLAYING = {"seed": "ABC", "deck": "BLUE", "stake": "WHITE", "ante": 3, "round": 8, "phase": "selecting_hand",
           "blind": 3000, "chips": 1200, "blind title": "The Hook", "hands": 2, "discards": 1, "money": 12}


# ── Lines ──

def test_parse_privmsg_and_ping():
    assert twitch.parse(":viewer!viewer@viewer.tmi.twitch.tv PRIVMSG #chan :!run now") == ("PRIVMSG", "viewer", "!run now")
    assert twitch.parse("PING :tmi.twitch.tv") == ("PING", "", "tmi.twitch.tv")


def test_run_line_while_playing():
    line = twitch.run_line({"game": PLAYING})
    assert line.startswith("Ante 3, round 8, playing. The Hook: 1,200 of 3,000, 2 hands and 1 discards left.")
    assert "Seed ABC, BLUE deck, WHITE stake." in line


def test_run_line_without_a_game():
    assert twitch.run_line(None) == "No run going right now."
    assert twitch.run_line({"game": {}}) == "No run going right now."


def test_why_line_names_moves_and_drops_unlikely_ones():
    considering = [
        {"move": "Play", "hand": "Pair", "cards": [{"rank": "K", "suit": "♥"}, {"rank": "K", "suit": "♠"}], "p": 0.7},
        {"move": "Buy", "item": {"name": "Gros Michel"}, "p": 0.25},
        {"move": "Discard", "p": 0.01},
    ]
    assert twitch.why_line({"game": {"considering": considering}}) == \
        "Weighing: Play Pair (K♥ K♠) 70%, Buy Gros Michel 25%"


def test_record_best_and_model_lines():
    now = {"games": 4, "wins": 1, "mean ante": 5.25, "checkpoint": "u7", "model": "C:/r/night5/u7.pt"}
    assert twitch.record_line(now) == "This stream: 1 wins in 4 runs (25%), mean ante 5.25."
    assert twitch.model_line(now) == "Playing save u7 of run night5."
    games = [{"outcome": "lost", "ante": 6, "seed": "A"},
             {"outcome": "won", "ante": 9, "endless ante": 11, "seed": "B"},
             {"outcome": "won", "ante": 9, "endless ante": 10, "seed": "C"}]
    assert twitch.best_line(games) == "2 wins on stream so far. Furthest: endless ante 11 (seed B)."
    assert twitch.best_line(games[:1]) == "No wins yet. Furthest: ante 6 (seed A)."


def test_ended_lines():
    assert twitch.ended_line({"outcome": "lost", "ante": 6, "round": 17, "seed": "A"}, "The Needle") == \
        "Run over: lost to The Needle at ante 6, round 17 (seed A)."
    assert twitch.ended_line({"outcome": "won", "endless ante": 11, "endless cut": None, "seed": "B"}, "") == \
        "Endless over at ante 11 (seed B)."
    assert twitch.ended_line({"outcome": "won", "endless cut": "divergence"}, "") is None
    assert twitch.ended_line({"outcome": "divergence"}, "") is None


def test_title_fills_known_names_and_keeps_others():
    assert twitch.title_text("AI Balatro | {wins}/{games} ({rate}) | {model} {other}",
                             {"games": 4, "wins": 1, "checkpoint": "u7"}) == "AI Balatro | 1/4 (25%) | u7 {other}"


# ── Watching the files ──

def test_watcher_skips_old_games_and_names_the_blind(tmp_path):
    add_games(tmp_path, {"seed": "OLD", "outcome": "lost", "ante": 2})
    write_now(tmp_path, **PLAYING)
    w = twitch.Watcher(tmp_path)
    assert w.poll()[1] == []
    add_games(tmp_path, {"seed": "ABC", "outcome": "lost", "ante": 3, "round": 8})
    _, events = w.poll()
    assert events == [("ended", {"seed": "ABC", "outcome": "lost", "ante": 3, "round": 8}, "The Hook")]
    assert w.poll()[1] == []


def test_watcher_waits_for_a_whole_line(tmp_path):
    w = twitch.Watcher(tmp_path)
    (tmp_path / "games.jsonl").write_text('{"seed": "A", "outc')
    assert w.poll()[1] == []
    with (tmp_path / "games.jsonl").open("a") as f:
        f.write('ome": "lost"}\n')
    assert [e[1]["seed"] for e in w.poll()[1]] == ["A"]


def test_watcher_reports_a_win_once_and_not_one_already_won(tmp_path):
    write_now(tmp_path, **{**PLAYING, "won": True})
    w = twitch.Watcher(tmp_path)
    assert w.poll()[1] == []
    write_now(tmp_path, **{**PLAYING, "seed": "NEW"})
    assert w.poll()[1] == []
    write_now(tmp_path, **{**PLAYING, "seed": "NEW", "won": True})
    assert [e[0] for e in w.poll()[1]] == ["won"]
    assert w.poll()[1] == []


# ── The bot ──

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make_bot(tmp_path, clock, **config):
    said, scenes, titles, logged = [], [], [], []
    cfg = {**twitch.DEFAULTS, "obs_game_scene": "Game", "obs_break_scene": "Break", "obs_break_seconds": 10,
           "title": "{wins}/{games}", **config}
    bot = twitch.Bot(tmp_path, cfg, said.append, scenes.append, titles.append, logged.append, clock)
    return bot, said, scenes, titles, logged


def test_reply_answers_commands_with_a_cooldown(tmp_path):
    clock = Clock()
    bot, *_ = make_bot(tmp_path, clock)
    now = {"game": PLAYING}
    assert bot.reply("!run", now).startswith("Ante 3")
    assert bot.reply("!RUN please", now) is None
    assert bot.reply("hello", now) is None
    clock.t += twitch.COOLDOWN
    assert bot.reply("!run", now).startswith("Ante 3")
    assert bot.reply("!commands", now).startswith("Commands: !run")


def test_run_end_posts_switches_scene_and_sets_title(tmp_path):
    clock = Clock()
    bot, said, scenes, titles, _ = make_bot(tmp_path, clock)
    now = {"games": 5, "wins": 1}
    bot.react(now, [("ended", {"outcome": "lost", "ante": 4, "round": 11, "seed": "S"}, "The Wall")])
    assert said == ["Run over: lost to The Wall at ante 4, round 11 (seed S)."]
    assert scenes == ["Break"] and titles == ["1/5"]
    clock.t += 9
    bot.react(now, [])
    assert scenes == ["Break"]
    clock.t += 1
    bot.react(now, [])
    assert scenes == ["Break", "Game"]
    bot.react(now, [("ended", {"outcome": "divergence"}, "")])
    assert titles == ["1/5"]  # unchanged title is not sent again
    assert len(said) == 1


def test_a_failing_outside_world_is_logged_not_raised(tmp_path):
    clock = Clock()
    bot, _, _, _, logged = make_bot(tmp_path, clock)

    def broken(_):
        raise obs.ObsError("OBS is not reachable")

    bot.scene = bot.say = broken
    bot.react({}, [("ended", {"outcome": "lost", "ante": 1}, "")])
    assert any("OBS failed" in line for line in logged) and any("chat failed" in line for line in logged)
    assert bot.back_at is None


def test_no_scene_switch_without_both_scenes(tmp_path):
    bot, _, scenes, _, _ = make_bot(tmp_path, Clock(), obs_game_scene="")
    bot.react({}, [("ended", {"outcome": "lost"}, "")])
    assert scenes == []


# ── Chat connection ──

class FakeSock:
    def __init__(self, chunks):
        self.chunks, self.sent = list(chunks), []

    def recv(self, _):
        if not self.chunks:
            raise socket.timeout()
        return self.chunks.pop(0)

    def sendall(self, data):
        self.sent.append(data.decode())


def chat_with(chunks):
    chat = twitch.Chat("Bot", "tok", "Chan")
    chat.sock = FakeSock(chunks)
    chat.heard = 1e18
    return chat


def test_chat_answers_ping_and_splits_lines():
    chat = chat_with([b"PING :tmi.twitch.tv\r\n:a!a@a PRIVMSG #chan :!r", b"un\r\n"])
    assert chat.read() == []
    assert chat.sock.sent == ["PONG :tmi.twitch.tv\r\n"]
    assert chat.read() == [("a", "!run")]
    chat.say("hi\nthere")
    assert chat.sock.sent[-1] == "PRIVMSG #chan :hi there\r\n"


def test_chat_login_failure_and_closed_line():
    with pytest.raises(twitch.AuthFailed):
        chat_with([b":tmi.twitch.tv NOTICE * :Login authentication failed\r\n"]).read()
    with pytest.raises(ConnectionError):
        chat_with([b""]).read()


# ── OBS ──

class FakeWs:
    def __init__(self, replies):
        self.replies, self.sent, self.closed = list(replies), [], False

    def recv(self):
        if not self.replies:
            raise websocket.WebSocketConnectionClosedException("closed")
        return json.dumps(self.replies.pop(0))

    def send(self, text):
        self.sent.append(json.loads(text))

    def close(self):
        self.closed = True


def test_obs_logs_in_and_switches_scene():
    hello = {"op": 0, "d": {"authentication": {"salt": "s", "challenge": "c"}}}
    ws = FakeWs([hello, {"op": 2, "d": {}},
                 {"op": 7, "d": {"requestId": "1", "requestStatus": {"result": True}}}])
    client = obs.Obs(4455, "pw", connect=lambda url, timeout: ws)
    client.scene("Break")
    identify, request = ws.sent
    assert identify["d"]["authentication"] == obs.auth_string("pw", "s", "c")
    assert request["d"]["requestType"] == "SetCurrentProgramScene"
    assert request["d"]["requestData"] == {"sceneName": "Break"}


def test_obs_wrong_password_and_unknown_scene():
    hello = {"op": 0, "d": {"authentication": {"salt": "s", "challenge": "c"}}}
    client = obs.Obs(4455, "bad", connect=lambda url, timeout: FakeWs([hello]))
    with pytest.raises(obs.ObsError, match="password"):
        client.scene("Break")
    refused = {"op": 7, "d": {"requestId": "1", "requestStatus": {"result": False, "comment": "No source was found"}}}
    client = obs.Obs(connect=lambda url, timeout: FakeWs([{"op": 0, "d": {}}, {"op": 2, "d": {}}, refused]))
    with pytest.raises(obs.ObsError, match="No source"):
        client.scene("Nope")


def test_obs_unreachable_is_an_obs_error():
    def refuse(url, timeout):
        raise ConnectionRefusedError("refused")

    with pytest.raises(obs.ObsError, match="not reachable"):
        obs.Obs(connect=refuse).scene("Game")


# ── Login ──

def answer(status, body):
    return httpx.Response(status, json=body)


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    monkeypatch.setattr(twitch, "TOKEN", tmp_path / "token.json")
    monkeypatch.setattr(twitch, "CONFIG", tmp_path / "config.json")
    return tmp_path / "token.json"


def test_device_login_waits_then_keeps_the_token(token_file, monkeypatch):
    posts = iter([answer(400, {"message": "authorization_pending"}),
                  answer(200, {"access_token": "A", "refresh_token": "R"})])
    monkeypatch.setattr(httpx, "post", lambda *a, **k: next(posts))
    monkeypatch.setattr(httpx, "get", lambda *a, **k: answer(200, {"login": "drlat", "user_id": "42"}))
    token = twitch.finish_login("cid", {"device_code": "D", "interval": 0, "expires_in": 60}, sleep=lambda s: None)
    assert token == {"access_token": "A", "refresh_token": "R", "login": "drlat", "user_id": "42"}
    assert json.loads(token_file.read_text())["login"] == "drlat"
    assert twitch.logged_in_as() == "drlat"


def test_device_login_refused(token_file, monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: answer(400, {"message": "access_denied"}))
    with pytest.raises(twitch.LoginError, match="access_denied"):
        twitch.finish_login("cid", {"device_code": "D", "interval": 0}, sleep=lambda s: None)


def test_session_refreshes_a_lapsed_token(token_file, monkeypatch):
    token_file.write_text(json.dumps({"access_token": "OLD", "refresh_token": "R1", "login": "d", "user_id": "1"}))
    sent = []

    def post(url, data, timeout):
        sent.append(data)
        return answer(200, {"access_token": "NEW", "refresh_token": "R2"})

    def get(url, headers, timeout):
        ok = headers["Authorization"] == "OAuth NEW"
        return answer(200, {"login": "d", "user_id": "1"}) if ok else answer(401, {"message": "invalid access token"})

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(httpx, "get", get)
    assert twitch.session("cid")["access_token"] == "NEW"
    assert sent[0]["grant_type"] == "refresh_token" and sent[0]["refresh_token"] == "R1"
    assert json.loads(token_file.read_text())["refresh_token"] == "R2"


def test_not_logged_in(token_file):
    with pytest.raises(twitch.LoginError, match="not logged in"):
        twitch.session("cid")


def test_enabled_needs_a_client_id(token_file):
    assert not twitch.enabled()
    twitch.save_config({"enabled": True})
    assert not twitch.enabled()
    twitch.save_config({"client_id": "cid"})
    assert twitch.enabled()
