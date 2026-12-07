# Installation

## Prerequisites

- **Balatro** (Steam)
- **[Lovely](https://github.com/ethangreen-dev/lovely-injector)** mod loader for Balatro
- **[Steamodded](https://github.com/Steamodded/smods)** mod framework — required by balatrobot
- **[balatrobot mod](https://github.com/DrLatBC/balatrobot)** (our fork) installed into Balatro — provides the JSON-RPC server the stream's player talks to
- **Python 3.13+**

> **Why our fork?** Jack Potts requires API fields and fixes not yet in [upstream balatrobot](https://github.com/coder/balatrobot): edition scoring values, joker ability data, The Ox's locked hand, Ancient Joker suit, The Idol's round-target card, boss blind forcing, endless mode support, and several endpoint hang fixes. A [PR is open](https://github.com/coder/balatrobot/pull/181) to merge most of these upstream — once accepted, the official mod will work for those changes. Until then, use our fork.

## Install

```bash
git clone https://github.com/DrLatBC/JackPotts.git
cd JackPotts
pip install -e ".[dev]"
pip install -e ../balatrobot     # our fork, cloned next to this repo
```

The `dev` extra adds `pytest` and related tooling. Installing the fork editable provides both the `balatrobot` client library and the `balatrobot serve` CLI the stream launches, so fork changes apply without reinstalling. Don't run the server through `uvx balatrobot`: that pulls the latest PyPI release, which can drift ahead of the fork's Lua mod installed in Balatro.

## Environment config

Create `.env.local` in the repo root (gitignored, loaded automatically):

```ini
BALATRO_EXE=G:\SteamLibrary\steamapps\common\Balatro\Balatro.exe
LOVELY_DLL=G:\SteamLibrary\steamapps\common\Balatro\version.dll
```

Adjust paths to match your Steam library. The stream finds `balatrobot` next to the Python running it; set `BALATROBOT_EXE` only to point at a different install.

### Optional: JackPotts dashboard

To push learning runs to a dashboard instance, add:

```ini
JACKPOTTS_URL=https://your-dashboard.example
JACKPOTTS_API_KEY=...
```

Leaving these blank disables the dashboard client entirely: everything runs the same, just without remote reporting.

## Build the scoring kernel

`kernel/` holds hand search and scoring in Rust, and it is the only scorer: the code that uses it stops at import if it isn't built. It needs Rust (`winget install --id Rustlang.Rustup -e`) and, on Windows, Visual Studio's "Desktop development with C++" workload with a Windows SDK. Every environment that scores gets its own build: the panel's `.venv`, the learning code's `.venv-rl` and, if you set it up, `.venv-gpu`. From the repo root:

```powershell
.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps .\kernel\py
```

```powershell
.venv-rl\Scripts\python.exe -m pip install --force-reinstall --no-deps .\kernel\py
```

```powershell
.venv-gpu\Scripts\python.exe -m pip install --force-reinstall --no-deps .\kernel\py
```

Each build carries a hash of the sources under `kernel/` (`jackpotts_kernel.SOURCE_HASH`, stamped by `kernel/py/build.rs`). On import, `domain/scoring/kernel_source.py` hashes the repo's `kernel/` the same way and refuses a build that doesn't match, with the environment and the command to rebuild it. So rebuild every environment after any change under `kernel/`, including a pull that brings one, and only while no learning run or stream is playing: a running one holds the built module open. `tests/test_kernel_source.py` covers the check; `tests/test_kernel_cases.py` checks the kernel against its saved answers (`tests/kernel_expected.json`) on generated hands and lineups.

## Learning environment

The learning code in `rl/` runs from its own environment, `.venv-rl`: Python 3.13, PyTorch for the CPU and the Jackdaw simulator, at the versions pinned in `rl/requirements-cpu.txt` (which takes everything but PyTorch from `rl/requirements.txt`). Create it from the repo root, then build the scoring kernel into it as [Build the scoring kernel](#build-the-scoring-kernel) shows:

```powershell
py -3.13 -m venv .venv-rl
.venv-rl\Scripts\python.exe -m pip install -r rl\requirements-cpu.txt
```

To rebuild it, delete `.venv-rl` while no learning run or stream is using it and run the same steps. Jackdaw installs from the release of our fork, [DrLatBC/jackdaw-balatro](https://github.com/DrLatBC/jackdaw-balatro) (branch `fast-reads`), checked against the pinned hash; PyPI's `jackdaw` is an unrelated package. To move to a newer PyTorch, change its pin, rebuild, and run the learning-code tests ([Testing](testing.md#learning-code-tests)).

The fork is upstream Jackdaw 0.2.6 plus two smaller reads of the game, `bot_view_compact` (with `sight`, what a player knows that balatrobot's view leaves out) and `scoring_snapshot`, which `rl/jackdaw_access.py` needs; upstream's own wheel doesn't have them. It also carries one rule fix from upstream 1.1.0: a joker that Ceremonial Dagger or Madness destroys gives back its hand size before the round's first deal. Upstream 0.3.0 changed the observation and 0.4.0 the action space, so saved models don't carry over to them. To change the fork, raise the `+jackpotts.N` label in its `pyproject.toml`, build the wheel from its checkout with `python -m pip wheel . --no-deps -w dist`, publish it as a release tagged `jackpotts-0.2.6.N`, then update the pin's address and hash in `rl/requirements.txt` and `WRITTEN_FOR` in `rl/jackdaw_access.py`.

`balatro_bot` is not installed into `.venv-rl` or `.venv-gpu`: `rl` puts its own checkout's `src` on the path, so a worktree runs its own bot code on whichever environment it uses, not the one checkout an editable install would point at.

`python -m rl.text`, which rebuilds `rl/data/text_embeddings.npz` from the game's card text, also needs `transformers`. It is not pinned: install it into `.venv-rl` for that step.

## GPU learning runs (optional)

A learning run with DEVICE GPU (`rl.ppo train --device gpu`) plays and learns on an AMD Radeon card through AMD's ROCm build of PyTorch, kept in its own environment, `.venv-gpu`. The ROCm build runs CPU work several times slower than `.venv-rl`'s, so only GPU runs use it. Set it up from the repo root, naming your card's `device-gfx…` extra (AMD's TheRock `RELEASES.md` lists them; the RX 6900 XT is `gfx1030`):

```powershell
py -3.13 -m venv .venv-gpu
.venv-gpu\Scripts\python.exe -m pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ "torch[device-gfx1030]"
.venv-gpu\Scripts\python.exe -m pip install -r rl\requirements.txt .\kernel\py
.venv-gpu\Scripts\python.exe -m pytest rl\tests\test_device.py -q
```

PyTorch is the one package `.venv-gpu` doesn't pin: AMD's nightly index doesn't keep old builds. The build in use is `torch==2.15.0+rocm10.4.0a20261204` with `amd-torch-device-gfx1030`; if a newer nightly misbehaves, `test_device.py` is the check.

`rl.model.pick_device` takes the first GPU that runs a kernel: a Ryzen's built-in graphics is listed too, and fails on a build made for another chip. `rl/tests/test_device.py` checks that the GPU plays, scores and learns as the CPU does; it skips where no GPU runs.

## Verify install

```bash
pytest -q
```

All unit tests should pass without a running game.
