"""The policy's input layout, its heads and its play, on the fixture games."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from jackdaw.engine.data import load
from jackdaw.env.action_space import ActionType
from jackdaw.env.game_spec import FactoredAction

from rl import dataset
from rl.evaluate import play, playstyle, score_over_target, summary
from rl.table import DECK, STAKE
from rl.model import (
    ADDED, Policy, Prepared, act, choose, complete, heads, load_model, load_optimizer,
    save_model, save_optimizer, scored,
)
from rl.train import distill_loss, loss_of, measure, report, train

KEYS = [""] + sorted(load("centers"))


@pytest.fixture(scope="module")
def prep(shard) -> Prepared:
    return Prepared(shard)


@pytest.fixture(scope="module")
def model() -> Policy:
    torch.manual_seed(0)
    return Policy(width=32, layers=1).eval()


def test_tokens_follow_the_observation_lists(prep, shard):
    counts = np.stack([shard[n + "_n"] for n in ("hand", "joker", "cons", "shop", "pack")], 1)
    assert (prep.tok_len == counts.sum(1)).all()
    i = int(np.flatnonzero(counts.min(1) > 0)[0]) if (counts.min(1) > 0).any() else int(
        np.argmax(counts.sum(1)))
    lists = prep.cats[prep.tok_start[i]:prep.tok_start[i + 1], 0]
    assert lists.tolist() == [k + 1 for k in range(5) for _ in range(counts[i, k])]


def test_buy_labels_point_at_the_right_token(prep, shard):
    seen = set()
    for i in range(len(shard)):
        t = int(prep.act_type[i])
        prefix = {int(ActionType.RedeemVoucher): "v_", int(ActionType.OpenBooster): "p_",
                  int(ActionType.SellJoker): "j_", int(ActionType.UseConsumable): "c_"}.get(t)
        if prefix is None:
            continue
        one = np.array([i])
        base = prep.entity_base(one, prep.act_type[one])[0]
        token = prep.tok_start[i] + base + prep.act_entity[i]
        assert KEYS[prep.cats[token, 1]].startswith(prefix)
        mask = prep.entity_mask(one, prep.act_type[one], int(prep.tok_len[i]))[0]
        assert mask[base + prep.act_entity[i]]
        assert mask.sum() == shard.entity_mask(i, t).sum()
        seen.add(prefix)
    assert seen == {"v_", "p_", "j_", "c_"}


def test_every_stored_action_is_among_the_choices_the_heads_score(prep, model):
    with torch.no_grad():
        out = heads(model, prep, np.arange(prep.n))  # raises if a stored selection is illegal
    logits, label = out.type
    assert torch.isfinite(logits[torch.arange(len(label)), label]).all()
    _, logits, label, _ = out.item
    assert torch.isfinite(logits[torch.arange(len(label)), label]).all()
    assert sum(len(g) for g, *_ in out.sets) == int((prep.act_cards != 0).sum())
    assert torch.isfinite(loss_of(out))


def test_a_given_move_is_filled_in_with_the_policys_likeliest_choices(prep, model):
    idx = np.arange(prep.n)
    greedy, logp, _ = act(model, prep, idx)
    for given in (
        [FactoredAction(m.action_type) for m in greedy],
        [FactoredAction(m.action_type, entity_target=m.entity_target) for m in greedy],
        greedy,
    ):
        filled, filled_logp = complete(model, prep, idx, given)
        assert filled == greedy
        assert np.array_equal(filled_logp, logp)


def test_a_moves_log_probability_is_the_same_given_or_stored(prep, model):
    stored = [prep.ex.action(i) for i in range(prep.n)]
    _, given = complete(model, prep, np.arange(prep.n), stored)
    with torch.no_grad():
        logp, entropy, _ = scored(model, prep, np.arange(prep.n))
    assert np.allclose(given, logp.numpy(), atol=1e-5)
    assert (entropy.numpy() >= -1e-6).all()


def test_a_saved_policy_loads_with_its_settings_and_plays_as_saved(prep, tmp_path):
    torch.manual_seed(1)
    policy = Policy(width=32, layers=1, heads=2).eval()
    save_model(tmp_path / "p.pt", policy, {"steps": 7})
    loaded, meta = load_model(tmp_path / "p.pt")
    assert meta == {"steps": 7}
    assert loaded.config == {"width": 32, "layers": 1, "heads": 2, "dropout": 0.0}
    a, b = act(policy, prep), act(loaded, prep)
    assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])


def test_a_checkpoint_saved_before_the_networks_later_parts_loads_and_plays_as_saved(prep, tmp_path):
    torch.manual_seed(2)
    policy = Policy(width=32, layers=1).eval()
    save_model(tmp_path / "p.pt", policy, {})
    saved = torch.load(tmp_path / "p.pt", weights_only=False)
    saved["config"] = {"width": 32, "layers": 1}
    saved["state"] = {k: v for k, v in saved["state"].items() if not k.startswith(ADDED)}
    torch.save(saved, tmp_path / "old.pt")
    loaded, _ = load_model(tmp_path / "old.pt")
    assert act(loaded, prep)[0] == act(policy, prep)[0]


def test_an_optimizer_saved_and_loaded_carries_its_moments(prep, tmp_path):
    policy = Policy(width=32, layers=1)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    scored(policy, prep, np.arange(64))[0].sum().backward()
    opt.step()
    save_optimizer(tmp_path / "optim.pt", opt)
    again = torch.optim.Adam(policy.parameters(), lr=1e-3)
    load_optimizer(tmp_path / "optim.pt", again)
    for p in policy.parameters():
        if p in opt.state:
            assert torch.equal(opt.state[p]["exp_avg"], again.state[p]["exp_avg"])


def test_chosen_actions_are_legal(prep, model, shard):
    actions = choose(model, prep)
    assert len(actions) == len(shard)
    for i, action in enumerate(actions):
        t = action.action_type
        assert shard["type_mask"][i][t]
        if action.entity_target is not None:
            assert shard.entity_mask(i, t)[action.entity_target]
        if t in (ActionType.PlayHand, ActionType.Discard):
            cards = action.card_target
            assert 1 <= len(cards) <= 5
            assert shard.rows("card_mask", i)[list(cards)].all()
            forced = int(shard["forced"][i])
            assert forced < 0 or forced in cards


def test_training_lowers_the_loss_and_agreement_is_reported(prep, shard):
    idx = np.arange(prep.n)
    model, prior, history = train(
        prep, idx, idx, steps=60, batch=128, lr=2e-3, config={"width": 32, "layers": 1},
        log=lambda line: None,
    )
    with torch.no_grad():
        fresh = float(loss_of(heads(Policy(width=32, layers=1), prep, idx[:512])))
        trained = float(loss_of(heads(model.eval(), prep, idx[:512])))
    assert trained < fresh
    r = report(measure(model, prep, idx, prior))
    assert r["held-out examples"] == prep.n
    assert 0 <= r["cards"] <= 1 and 0 <= r["item"] <= 1
    assert r["action type"] > r["action type, most common legal type"] - 0.2
    assert set(r["by action type"]) >= {"PlayHand", "BuyCard", "SwapJokersLeft"}


def test_a_policy_is_no_distance_from_itself_and_some_from_another(prep, model):
    idx = np.arange(min(prep.n, 512))
    with torch.no_grad():
        same = float(distill_loss(heads(model, prep, idx), heads(model, prep, idx), 1.0))
        torch.manual_seed(1)
        other = Policy(width=32, layers=1).eval()
        apart = float(distill_loss(heads(other, prep, idx), heads(model, prep, idx), 1.0))
    assert same == pytest.approx(0.0, abs=1e-6)
    assert apart > 0.01


def test_a_student_of_another_shape_moves_toward_its_teacher(prep, model):
    idx = np.arange(prep.n)
    config = {"width": 48, "layers": 2, "heads": 2}
    student, prior, history = train(
        prep, idx, idx, steps=60, batch=128, lr=2e-3, config=config, teacher=model,
        log=lambda line: None,
    )
    assert student.config["width"] == 48 and student.config["heads"] == 2
    with torch.no_grad():
        torch.manual_seed(0)
        fresh = float(distill_loss(heads(Policy(**config).eval(), prep, idx[:512]),
                                   heads(model, prep, idx[:512]), 0.0))
        taught = float(distill_loss(heads(student.eval(), prep, idx[:512]),
                                    heads(model, prep, idx[:512]), 0.0))
    assert taught < fresh
    assert "teacher loss" in report(measure(student, prep, idx, prior, teacher=model))


def test_a_policy_plays_games_to_an_end_without_a_refused_action(model, shard):
    games = [(str(shard["g_seed"][g]), str(shard["g_deck"][g]), int(shard["g_stake"][g]))
             for g in range(shard.n_games)]
    rows = play(model, games, parallel=3, max_steps=400)
    assert sorted(r["seed"] for r in rows) == sorted(g[0] for g in games)
    for r in rows:
        assert r["cut"] in (None, "step limit"), r
        assert 1 <= r["ante"] <= 9
    s = summary(rows)
    assert s["games"] == 5 and 0 <= s["win rate"] <= 1
    style = playstyle(rows)
    assert sum(h["per game"] for h in style["hands"].values()) > 0
    assert all(h["level"] >= 1 for h in style["hands"].values())
    assert all(k.startswith("j_") and 0 < v <= 1 for k, v in style["jokers"].items())
    for r in rows:
        antes = [a for a, _ in r["beaten"]]
        assert antes == sorted(antes) and all(1 <= a <= r["ante"] for a in antes)
    if any(r["beaten"] for r in rows):
        assert s["score over target"]["blinds"] == sum(len(r["beaten"]) for r in rows)


def test_recorded_games_list_every_hand_played_and_each_pack_pick(model, shard):
    games = [(str(shard["g_seed"][g]), str(shard["g_deck"][g]), int(shard["g_stake"][g]))
             for g in range(shard.n_games)]
    rows = play(model, games, parallel=3, max_steps=400, record=True)
    for r in rows:
        counted = {}
        for _, hand in r["plays"]:
            counted[hand] = counted.get(hand, 0) + 1
        assert counted == {n: p for n, (p, _) in r["hands"].items() if p}
        assert [s for s, _ in r["plays"]] == sorted(s for s, _ in r["plays"])
        for pick in r["packs"]:
            assert pick["offer"] and (pick["pick"] is None or pick["pick"] in pick["offer"])
    assert "packs" not in play(model, games[:1], parallel=1, max_steps=50)[0]


WINNER = Path(__file__).resolve().parents[1] / "data" / "ppo" / "decisions6k"


@pytest.mark.skipif(not (WINNER / "u00018.pt").exists(), reason="needs a model that wins")
def test_endless_play_keeps_the_won_game_and_adds_how_far_it_went():
    model, _ = load_model(WINNER / "u00018.pt")
    checked = json.loads((WINNER / "check_u00018.json").read_text())["games"]
    games = [(g["seed"], DECK, STAKE) for g in checked if g["won"]][:2]
    games.append(next((g["seed"], DECK, STAKE) for g in checked if not g["won"]))
    plain = {r["seed"]: r for r in play(model, games, parallel=3)}
    endless = {r["seed"]: r for r in play(model, games, parallel=3, endless=True)}
    s = summary(list(endless.values()))
    assert s["endless ante"] >= 9 and s["endless max"] >= s["endless ante"]
    for seed, r in endless.items():
        base = plain[seed]
        if base["won"]:
            assert r.pop("endless ante") >= 9 and "endless cut" in r
            r.pop("endless cut")
            assert r.pop("steps") > base.pop("steps")  # steps count the endless part too
        assert r == base


def test_playstyle_averages_over_every_game():
    rows = [{"hands": {"Pair": [4, 2], "Flush": [1, 1]}, "jokers": ["j_mad", "j_mad", "j_egg"]},
            {"hands": {"Pair": [2, 1]}, "jokers": ["j_mad"]}]
    style = playstyle(rows)
    assert style["hands"]["Pair"] == {"per game": 3.0, "level": 1.5}
    assert style["hands"]["Flush"] == {"per game": 0.5, "level": 1.0}
    assert style["jokers"] == {"j_mad": 1.0, "j_egg": 0.5}


def test_score_over_target_averages_the_log_and_splits_it_by_ante():
    got = score_over_target([[1, 0.0], [1, 2.0], [2, 1.0]])
    assert got["blinds"] == 3 and got["mean log"] == 1.0
    assert got["median"] == pytest.approx(math.e)
    assert got["mean log by ante"] == {"1": 1.0, "2": 1.0}


def test_views_become_examples_for_the_model(shard):
    from rl.playback import env_view, make_env

    env = make_env("b_blue", 1)
    _, _, info = env.reset(seed=str(shard["g_seed"][0]))
    ex = dataset.examples_of([env_view(info)])
    assert len(ex) == 1
    assert np.array_equal(ex["glob"][0], shard["glob"][shard.game_examples(0)[0]])
