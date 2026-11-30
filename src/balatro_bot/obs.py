"""A small OBS client: switch the program scene over obs-websocket (protocol v5, built
into OBS 28 and later; Tools > WebSocket Server Settings)."""

from __future__ import annotations

import base64
import hashlib
import itertools
import json

import websocket

DEFAULT_PORT = 4455


class ObsError(Exception):
    pass


def auth_string(password: str, salt: str, challenge: str) -> str:
    """The answer to OBS's login challenge: base64(sha256(base64(sha256(password + salt)) + challenge))."""
    secret = base64.b64encode(hashlib.sha256((password + salt).encode()).digest()).decode()
    return base64.b64encode(hashlib.sha256((secret + challenge).encode()).digest()).decode()


class Obs:
    """Opens the connection on first use and again after it drops."""

    def __init__(self, port: int = DEFAULT_PORT, password: str = "",
                 connect=websocket.create_connection) -> None:
        self.url = f"ws://localhost:{port}"
        self.password = password
        self.connect = connect
        self.ws = None
        self.ids = itertools.count(1)

    def _open(self) -> None:
        ws = self.connect(self.url, timeout=5)
        try:
            hello = json.loads(ws.recv())
            identify = {"rpcVersion": 1, "eventSubscriptions": 0}
            challenge = hello.get("d", {}).get("authentication")
            if challenge:
                identify["authentication"] = auth_string(self.password, challenge["salt"], challenge["challenge"])
            ws.send(json.dumps({"op": 1, "d": identify}))
            try:
                reply = json.loads(ws.recv())
            except websocket.WebSocketConnectionClosedException:
                raise ObsError("OBS refused the password") from None
            if reply.get("op") != 2:
                raise ObsError("OBS did not accept the login")
        except BaseException:
            ws.close()
            raise
        self.ws = ws

    def close(self) -> None:
        if self.ws is not None:
            try:
                self.ws.close()
            except (OSError, websocket.WebSocketException):
                pass
        self.ws = None

    def request(self, kind: str, data: dict | None = None) -> dict:
        """One request's answer data; a dropped connection is opened again once."""
        for attempt in (0, 1):
            try:
                if self.ws is None:
                    self._open()
                rid = str(next(self.ids))
                self.ws.send(json.dumps({"op": 6, "d": {"requestType": kind, "requestId": rid,
                                                        "requestData": data or {}}}))
                while True:
                    msg = json.loads(self.ws.recv())
                    if msg.get("op") == 7 and msg["d"].get("requestId") == rid:
                        break
            except (OSError, websocket.WebSocketException) as e:
                self.close()
                if attempt:
                    raise ObsError(f"OBS is not reachable at {self.url}: {e}") from None
                continue
            status = msg["d"].get("requestStatus", {})
            if not status.get("result"):
                raise ObsError(status.get("comment") or f"OBS refused {kind}")
            return msg["d"].get("responseData") or {}
        raise AssertionError("unreachable")

    def scene(self, name: str) -> None:
        self.request("SetCurrentProgramScene", {"sceneName": name})
