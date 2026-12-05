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

`kernel/` holds hand search and scoring in Rust, and it is the only scorer: the code that uses it stops at import if it isn't built. It needs Rust (`winget install --id Rustlang.Rustup -e`) and, on Windows, Visual Studio's "Desktop development with C++" workload with a Windows SDK. Build it into the panel's environment, `.venv`, from the repo root:

```powershell
$env:VIRTUAL_ENV = "$PWD\.venv"
.venv\Scripts\python.exe -m pip install maturin
Set-Location kernel\py
..\..\.venv\Scripts\maturin.exe develop --release
Set-Location ..\..
```

The learning code in `.venv-rl` orders plays through the kernel too. Build a wheel for it and install it there:

```powershell
Set-Location kernel\py
..\..\.venv\Scripts\maturin.exe build --release -i ..\..\.venv-rl\Scripts\python.exe -o ..\..\dist
Set-Location ..\..
.venv-rl\Scripts\python.exe -m pip install --force-reinstall --no-deps (Get-ChildItem dist\jackpotts_kernel-*.whl | Select-Object -Last 1).FullName
```

Rebuild after any change under `kernel/`, and only while no learning run or stream is playing: a running one holds the built module open. `tests/test_kernel_cases.py` checks the kernel against its saved answers (`tests/kernel_expected.json`) on generated hands and lineups.

## Learning environment

The learning code runs from its own environment, `.venv-rl`; the [README](../README.md#how-the-model-learns) has its setup.

## GPU learning runs (optional)

A learning run with DEVICE GPU (`rl.ppo train --device gpu`) plays and learns on an AMD Radeon card through AMD's ROCm build of PyTorch, kept in its own environment, `.venv-gpu`. The ROCm build runs CPU work several times slower than `.venv-rl`'s, so only GPU runs use it. Set it up from the repo root, naming your card's `device-gfx…` extra (AMD's TheRock `RELEASES.md` lists them; the RX 6900 XT is `gfx1030`):

```powershell
py -3.13 -m venv .venv-gpu
.venv-gpu\Scripts\python.exe -m pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ "torch[device-gfx1030]"
.venv-gpu\Scripts\python.exe -m pip install pytest sim\wheels\jackdaw-0.2.6-cp312-abi3-win_amd64.whl (Get-ChildItem dist\jackpotts_kernel-*.whl | Select-Object -Last 1).FullName
.venv-gpu\Scripts\python.exe -m pytest rl\tests\test_device.py -q
```

`rl.model.pick_device` takes the first GPU that runs a kernel: a Ryzen's built-in graphics is listed too, and fails on a build made for another chip. `rl/tests/test_device.py` checks that the GPU plays, scores and learns as the CPU does; it skips where no GPU runs.

## Verify install

```bash
pytest -q
```

All unit tests should pass without a running game.
