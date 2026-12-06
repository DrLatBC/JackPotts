from __future__ import annotations

import numpy as np
import torch

from rl import dataset
from rl.model import Policy, Prepared, choose
from rl.record import is_sampled, record


def test_sampled_share_is_spread_evenly():
    picks = [is_sampled(n, 0.25) for n in range(100)]
    assert sum(picks) == 25
    assert all(sum(picks[i:i + 4]) == 1 for i in range(0, 100, 4))
    assert not any(is_sampled(n, 0.0) for n in range(10))
    assert all(is_sampled(n, 1.0) for n in range(10))


def test_recorded_games_hold_the_moves_the_model_made(tmp_path):
    torch.manual_seed(0)
    model = Policy(width=32, layers=1)
    games = [(0, "RLT-rec-test-0000000", False), (1, "RLT-rec-test-0000001", True),
             (2, "RLT-rec-test-0000002", False)]
    rows = record(model, games, tmp_path, per_shard=2, max_steps=40)

    assert [r["n"] for r in sorted(rows, key=lambda r: r["n"])] == [0, 1, 2]
    paths = sorted(tmp_path.glob("shard_*.npz"))
    assert [p.name for p in paths] == ["shard_0000000_w00_0000.npz", "shard_0000000_w00_0001.npz"]
    ex = dataset.load_shards(paths)
    seeds = [str(s) for s in ex["g_seed"]]
    assert sorted(seeds) == [g[1] for g in games]
    sources = dict(zip(seeds, (str(s) for s in ex["g_source"])))
    assert sources == {"RLT-rec-test-0000000": "greedy", "RLT-rec-test-0000001": "sampled",
                       "RLT-rec-test-0000002": "greedy"}
    by_seed = {r["seed"]: r for r in rows}
    assert [int(n) for n in ex["g_n"]] == [by_seed[s]["decisions"] for s in seeds]

    # A greedy game's examples are the model's likeliest moves on the views it saw.
    greedy = np.flatnonzero(np.isin(ex["game"], [seeds.index(s) for s, k in sources.items()
                                                 if k == "greedy"]))
    again = choose(model, Prepared(ex), greedy)
    assert [a.action_type for a in again] == ex["act_type"][greedy].tolist()
    assert [-1 if a.entity_target is None else a.entity_target for a in again] == \
        ex["act_entity"][greedy].tolist()
    assert [dataset.cards_to_bits(a.card_target) for a in again] == \
        ex["act_cards"][greedy].tolist()
