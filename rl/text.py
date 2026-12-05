"""Text embeddings of every card's description: what the model knows of an item before
it has seen the item played.

``python -m rl.text`` reads the descriptions from the player's own copy of the game
(``Balatro.exe`` is a zip holding ``localization/en-us.lua``), fills each one's numbers
from Jackdaw's center configs, embeds the texts with a small sentence-embedding model and
writes ``rl/data/text_embeddings.npz``: one row per Jackdaw center id (row 0, an unknown
item, is zeros). The game's text is never written anywhere. The model adds a projection
of an item's row to its learned id embedding; without the file the rows are zeros and the
projection adds nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jackdaw.env.observation import NUM_CENTER_KEYS

D_TEXT = 384
"""The sentence-embedding model's output width."""
TABLE = Path(__file__).resolve().parent / "data" / "text_embeddings.npz"


def table() -> np.ndarray:
    """(NUM_CENTER_KEYS + 1, D_TEXT): each center id's embedding, zeros without the file."""
    if not TABLE.exists():
        return np.zeros((NUM_CENTER_KEYS + 1, D_TEXT), np.float32)
    with np.load(TABLE) as z:
        out = z["table"].astype(np.float32)
    if out.shape != (NUM_CENTER_KEYS + 1, D_TEXT):
        raise ValueError(f"{TABLE} is {out.shape}; expected {(NUM_CENTER_KEYS + 1, D_TEXT)}")
    return out


# -- building the table from the game's own files ------------------------------------

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SECTIONS = {"Joker": "Joker", "Tarot": "Tarot", "Planet": "Planet", "Spectral": "Spectral",
            "Voucher": "Voucher", "Back": "Back", "Enhanced": "Enhanced", "Edition": "Edition",
            "Booster": "Other"}
"""Each center set and the section of ``descriptions`` its text is under."""
# Ability fields that a card's config names differently.
_ABILITY = {"x_mult": "Xmult"}


def descriptions(lua: str) -> dict[str, tuple[str, list[str]]]:
    """``key: (name, text lines)`` for every entry of the localization's descriptions."""
    import re
    out = {}
    entry = re.compile(r'(\w+)\s*=\s*\{\s*name\s*=\s*"((?:[^"\\]|\\.)*)"\s*,\s*text\s*=\s*\{(.*?)\}\s*,?\s*\}',
                       re.S)
    for m in entry.finditer(lua):
        out.setdefault(m.group(1), (m.group(2), re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(3))))
    return out


def loc_vars(sources: list[str]) -> dict[str, list[str]]:
    """Per card name, effect or set, the expressions its description's ``#n#`` take: each
    ``loc_vars = {...}`` in the game's ``card.lua`` and ``common_events.lua``, keyed by
    the ``name``, ``effect`` or ``set`` its nearest ``if`` / ``elseif`` compares. Unlock
    texts (``unlock_condition``) are not descriptions and are skipped, and so are named
    fields (``colours = {...}``)."""
    import re
    out: dict[str, list[str]] = {}
    cond = re.compile(r"(?:if|elseif)\s+(.*?)\s+then", re.S)
    key = re.compile(r"(?:self\.ability|_c)\.(?:name|effect|set)\s*==\s*['\"]([^'\"]+)['\"]")
    for src in sources:
        for m in re.finditer(r"loc_vars\s*=\s*\{", src):
            body = _braced(src, m.end() - 1)
            if body is None or "unlock_condition" in body:
                continue
            before = list(cond.finditer(src, max(0, m.start() - 400), m.start()))
            if not before:
                continue
            names = key.findall(before[-1].group(1))
            exprs = [e for e in _split(body) if not re.match(r"^\w+\s*=[^=]", e)]
            for name in names:
                out.setdefault(name, exprs)
    return out


def _braced(src: str, at: int) -> str | None:
    """The text inside the braces that open at ``src[at]``."""
    depth = 0
    for i in range(at, len(src)):
        depth += {"{": 1, "}": -1}.get(src[i], 0)
        if depth == 0:
            return src[at + 1:i]
    return None


def _split(args: str) -> list[str]:
    """Top-level comma-separated expressions."""
    parts, depth, cur = [], 0, ""
    for ch in args:
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return parts + ([cur.strip()] if cur.strip() else [])


def evaluate(expr: str, config: dict) -> str | None:
    """A ``loc_vars`` expression's value from the card's config: field paths
    (``self.ability.extra.s_mult``, ``_c.config.extra``), ``localize(x, ...)`` of one, and
    arithmetic on numbers. None for anything that depends on the run."""
    import ast
    import re
    expr = expr.strip()
    m = re.fullmatch(r"localize\((.+?),\s*'[^']*'\)", expr)
    if m:
        expr = m.group(1)
    m = (re.fullmatch(r"localize\{(.*)\}", expr) and "'name_text'" in expr
         and re.search(r"key\s*=\s*([\w.]+)", expr))
    if m:  # another card's name, by its key in this card's config
        key = evaluate(m.group(1), config)
        from jackdaw.engine.data import load
        return (load("centers").get(key) or {}).get("name") if key else None
    if "G." in expr or "#" in expr or ".." in expr:
        return None

    def field(path: str):
        node = config
        for part in path.split("."):
            part = _ABILITY.get(part, part)
            if not isinstance(node, dict) or part not in node:
                raise KeyError(path)
            node = node[part]
        return node

    def lookup(m):
        value = field(m.group(2))
        if isinstance(value, str):
            raise ValueError(value)
        return repr(value)

    try:
        whole = re.fullmatch(r"(self\.ability|_c\.config)\.([\w.]+)", expr)
        if whole:
            value = field(whole.group(2))
            return value if isinstance(value, str) else _number(value)
        arith = re.sub(r"(self\.ability|_c\.config)\.([\w.]+)", lookup, expr)
        tree = ast.parse(arith, mode="eval")
        if not all(isinstance(n, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add,
                                  ast.Sub, ast.Mult, ast.Div, ast.USub)) for n in ast.walk(tree)):
            return None
        return _number(eval(compile(tree, "<loc_vars>", "eval"), {"__builtins__": {}}))
    except (KeyError, ValueError, SyntaxError, ZeroDivisionError, TypeError):
        return None


def _number(v) -> str:
    return str(int(v)) if isinstance(v, (int, float)) and float(v).is_integer() else str(v)


def card_texts() -> dict[str, str]:
    """Every Jackdaw center's description as plain text: ``"<set> <name>: <text>"``, the
    game's formatting removed and each ``#n#`` filled from the card's config, or ``N``
    where the value depends on the run."""
    import os
    import re
    import zipfile
    from jackdaw.engine.data import load
    game = os.environ.get("BALATRO_EXE")
    if not game:
        raise FileNotFoundError("Set BALATRO_EXE to the path of your Balatro.exe.")
    with zipfile.ZipFile(game) as z:
        lua = z.read("localization/en-us.lua").decode("utf-8")
        code = [z.read(f).decode("utf-8") for f in ("card.lua", "functions/common_events.lua")]
    desc, args = descriptions(lua), loc_vars(code)
    out = {}
    for key, center in load("centers").items():
        found = desc.get(key) or desc.get(re.sub(r"_\d+$", "", key))
        if found is None or center.get("set") not in SECTIONS:
            continue
        name, lines = found
        exprs = next((args[k] for k in (center.get("name", name), name, center.get("effect"), center["set"])
                      if k in args), [])
        values = [evaluate(e, center.get("config") or {}) for e in exprs]
        text = " ".join(lines)
        text = re.sub(r"#(\d+)#", lambda m: (values[int(m.group(1)) - 1]
                                            if int(m.group(1)) <= len(values) and values[int(m.group(1)) - 1]
                                            is not None else "N"), text)
        text = re.sub(r"\{[^}]*\}", "", text)
        out[key] = f"{center['set']} {name}: {' '.join(text.split())}"
    return out


def build() -> np.ndarray:
    """Embed every card's text (mean-pooled ``MODEL`` outputs, unit length)."""
    import torch
    from jackdaw.env.observation import center_key_id
    from transformers import AutoModel, AutoTokenizer
    texts = card_texts()
    tok, net = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    keys = sorted(texts)
    with torch.no_grad():
        enc = tok([texts[k] for k in keys], padding=True, truncation=True, return_tensors="pt")
        hidden = net(**enc).last_hidden_state
        mask = enc["attention_mask"][..., None].float()
        vec = (hidden * mask).sum(1) / mask.sum(1)
        vec = torch.nn.functional.normalize(vec, dim=-1).numpy()
    out = np.zeros((NUM_CENTER_KEYS + 1, D_TEXT), np.float32)
    for k, v in zip(keys, vec):
        out[center_key_id(k)] = v
    return out


def main() -> int:
    out = build()
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TABLE, table=out)
    print(f"{TABLE}: {int((np.abs(out).sum(1) > 0).sum())} of {NUM_CENTER_KEYS} items embedded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
