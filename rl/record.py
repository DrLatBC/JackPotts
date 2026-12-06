"""Record a saved policy's games as shards, for a new network to learn from
(``rl.train --teacher``).

    .venv-rl\\Scripts\\python.exe -m rl.record --model rl/data/ppo/cardsense/u00098.pt --name u98 --games 10000 --sampled 0.25 --workers 8

Game ``n`` plays seed ``train_seed("rec-<name>", n)``, apart from evaluation and check
seeds. A share ``--sampled`` of the games, spread evenly, draws every move from the
policy; the rest take its likeliest move. Each example is the view the policy saw and
the move it made, cards as chosen (the table plays them in the bot's order). Shards go to
``rl/data/distill/<name>/``, each worker writing its own every ``--per-shard`` games, a
game's ``source`` saying ``greedy`` or ``sampled``. ``--first`` adds games to a recording.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rl import dataset
from rl.evaluate import model_file
from rl.model import Policy, Prepared, act, load_model
from rl.selfplay import train_seed
from rl.table import DECK, MAX_STEPS, STAKE, Table

DATA = Path(__file__).resolve().parent / "data"


def is_sampled(n: int, share: float) -> bool:
    """Whether game ``n`` draws its moves: ``share`` of the games, spread evenly."""
    return int((n + 1) * share) > int(n * share)


def record(model: Policy, games: list[tuple[int, str, bool]], out: Path, *, worker: int = 0,
           first: int = 0, per_shard: int = 250, parallel: int = 64, deck: str = DECK, stake: int = STAKE,
           max_steps: int = MAX_STEPS, seed: int = 0) -> list[dict]:
    """Play each ``(n, seed, sampled)`` game to its end and write its examples to
    ``out/shard_<first>_w<worker>_<k>.npz``, ``per_shard`` games to a shard. Returns each game's
    end-of-run row with ``n``, ``sampled`` and ``decisions``."""
    generator = torch.Generator().manual_seed(seed * 1000 + worker)
    model.eval()
    rows: list[dict] = []
    writer, shards = dataset.ShardWriter(), 0

    def flush() -> None:
        nonlocal writer, shards
        if writer.n_games:
            writer.save(out / f"shard_{first:07d}_w{worker:02d}_{shards:04d}.npz")
            writer, shards = dataset.ShardWriter(), shards + 1

    waiting = list(reversed(games))
    active: list[dict] = []
    while waiting or active:
        while waiting and len(active) < parallel:
            n, s, sampled = waiting.pop()
            active.append({"n": n, "sampled": sampled, "moves": [],
                           "table": Table.start(s, deck, stake, max_steps=max_steps)})
        views = [slot["table"].view for slot in active]
        prep = Prepared(dataset.examples_of(views))
        drawn = np.array([slot["sampled"] for slot in active])
        actions: list = [None] * len(active)
        for idx, gen in ((np.flatnonzero(~drawn), None), (np.flatnonzero(drawn), generator)):
            if len(idx):
                with torch.no_grad():
                    chosen, _, _ = act(model, prep, idx, generator=gen)
                for i, a in zip(idx, chosen):
                    actions[i] = a
        still = []
        for slot, view, action in zip(active, views, actions):
            t = slot["table"]
            slot["moves"].append((view, action))
            step = t.step(action)
            if step.row is None:
                still.append(slot)
                continue
            g = t.game
            writer.start_game(t.seed, "sampled" if slot["sampled"] else "greedy", deck, stake)
            for v, a in slot["moves"]:
                writer.add(v, a)
            writer.end_game(step.row["won"], {"ante": int(g.ante), "round": int(g.round),
                                              "money": int(g.dollars)})
            rows.append({**step.row, "n": slot["n"], "sampled": slot["sampled"],
                         "decisions": len(slot["moves"])})
            if writer.n_games >= per_shard:
                flush()
        active = still
    flush()
    return rows


def _worker(args: tuple) -> list[dict]:
    config, state, games, out, kw = args
    torch.set_num_threads(1)
    model = Policy(**config)
    model.load_state_dict(state)
    return record(model, games, Path(out), **kw)


def record_split(model: Policy, games: list[tuple[int, str, bool]], out: Path, workers: int,
                 **kw) -> list[dict]:
    """``record`` with the games split over ``workers`` processes on ``.venv-rl``'s Python."""
    if workers <= 1:
        return record(model, games, out, **kw)
    from rl.parallel import cpu_spawn, cpu_weights
    state = cpu_weights(model)
    jobs = [(model.config, state, games[w::workers], str(out), {**kw, "worker": w})
            for w in range(workers) if games[w::workers]]
    with cpu_spawn() as ctx:
        pool = ctx.Pool(len(jobs))
    with pool:
        parts = pool.map(_worker, jobs)
    return sorted((r for part in parts for r in part), key=lambda r: r["n"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="a copy's name or a saved policy's .pt path")
    ap.add_argument("--name", required=True, help="the recording: rl/data/distill/<name>/")
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--first", type=int, default=0,
                    help="first game number, to add games to a recording")
    ap.add_argument("--sampled", type=float, default=0.25, help="share of games drawn, not greedy")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per-shard", type=int, default=250)
    args = ap.parse_args()

    out = DATA / "distill" / args.name
    if any(out.glob(f"shard_{args.first:07d}_*.npz")):
        print(f"{out} already holds games from {args.first}; pass --first past its games")
        return 1
    model, _ = load_model(model_file(args.model))
    games = [(n, train_seed(f"rec-{args.name}", n), is_sampled(n, args.sampled))
             for n in range(args.first, args.first + args.games)]
    started = time.perf_counter()
    rows = record_split(model, games, out, args.workers, first=args.first,
                        per_shard=args.per_shard)
    seconds = time.perf_counter() - started
    decisions = sum(r["decisions"] for r in rows)
    by = {}
    for kind in (False, True):
        part = [r for r in rows if r["sampled"] == kind]
        if part:
            by["sampled" if kind else "greedy"] = {
                "games": len(part), "win rate": sum(r["won"] for r in part) / len(part),
                "mean ante": sum(r["ante"] for r in part) / len(part),
                "decisions per game": sum(r["decisions"] for r in part) / len(part)}
    size = sum(p.stat().st_size for p in out.glob(f"shard_{args.first:07d}_*.npz"))
    summary = {"model": args.model, "games": len(rows), "decisions": decisions,
               "seconds": round(seconds), "decisions per second": decisions / seconds,
               "shard bytes": size, "bytes per decision": size / max(decisions, 1), **by}
    (out / f"record_{args.first:07d}.json").write_text(json.dumps({**summary, "args": vars(args)}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
