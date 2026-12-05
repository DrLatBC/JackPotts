"""The policy on a GPU acts, scores and learns as it does on the CPU. Skipped where no
GPU runs (``.venv-rl``); run from ``.venv-gpu`` to check it."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from rl.model import Policy, Prepared, act, pick_device
from rl.ppo import scored
from rl.train import load_model, save_model


def _gpu():
    try:
        return pick_device("gpu")
    except SystemExit:
        return None


GPU = _gpu()
pytestmark = pytest.mark.skipif(GPU is None, reason="no usable GPU in this environment")


@pytest.fixture(scope="module")
def prep(shard) -> Prepared:
    return Prepared(shard)


@pytest.fixture(scope="module")
def pair():
    torch.manual_seed(0)
    cpu = Policy(width=32, layers=1).eval()
    return cpu, copy.deepcopy(cpu).to(GPU)


def test_greedy_play_matches_the_cpu(prep, pair):
    cpu, gpu = pair
    a, logp_a, value_a = act(cpu, prep)
    b, logp_b, value_b = act(gpu, prep)
    assert a == b
    assert np.allclose(logp_a, logp_b, atol=1e-4)
    assert np.allclose(value_a, value_b, atol=1e-4)


def test_sampled_play_draws_from_the_cpu_generator(prep, pair):
    cpu, gpu = pair
    a = act(cpu, prep, generator=torch.Generator().manual_seed(7))[0]
    b = act(gpu, prep, generator=torch.Generator().manual_seed(7))[0]
    assert np.mean([x == y for x, y in zip(a, b)]) > 0.99


def test_learning_gradients_match_the_cpu(prep, pair):
    cpu, gpu = (copy.deepcopy(m).train() for m in pair)
    idx = np.arange(prep.n)
    grads = []
    for m in (cpu, gpu):
        logp, ent, value = scored(m, prep, idx)
        (logp.sum() + ent.sum() + value.sum()).backward()
        grads.append(torch.cat([p.grad.flatten().cpu() for p in m.parameters() if p.grad is not None]))
    assert float((grads[0] - grads[1]).norm() / grads[0].norm()) < 1e-5


def test_a_policy_saved_from_the_gpu_loads_on_the_cpu(tmp_path, pair):
    _, gpu = pair
    gpu.config = {"width": 32, "layers": 1}
    save_model(tmp_path / "p.pt", gpu, gpu.config, {})
    loaded, _ = load_model(tmp_path / "p.pt")
    assert loaded.device.type == "cpu"
    for k, v in gpu.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v.cpu())


def _where() -> tuple[str, str]:
    import sys
    return sys.prefix, torch.__file__


def test_play_workers_run_on_the_cpu_environment():
    from pathlib import Path
    from balatro_bot.config import venv_python
    from rl.parallel import cpu_spawn
    rl = Path(venv_python("rl")).parent.parent.resolve()
    with cpu_spawn() as ctx:
        pool = ctx.Pool(1)
    with pool:
        prefix, torch_file = pool.apply(_where)
    assert Path(prefix).resolve() == rl
    assert Path(torch_file).resolve().is_relative_to(rl)
