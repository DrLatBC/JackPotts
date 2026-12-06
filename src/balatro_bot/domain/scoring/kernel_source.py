"""Whether the built scoring kernel matches the repo's ``kernel/`` sources.

``kernel/py/build.rs`` stamps a hash of the sources into the module as
``SOURCE_HASH``; ``source_hash`` computes the same hash here, and the two must
stay in step. A build that misses a source change would score on old rules
without any other sign, so ``check`` refuses it at import.
"""

from __future__ import annotations

import os
import sys
import zlib
from pathlib import Path
from types import ModuleType

KERNEL_DIR = Path(__file__).resolve().parents[4] / "kernel"


class StaleKernelError(ImportError):
    """The installed kernel was built from other sources than the repo's."""


def _hashed_name(name: str) -> bool:
    return name.endswith(".rs") or name in ("Cargo.toml", "Cargo.lock", "pyproject.toml")


def _skipped_dir(name: str) -> bool:
    return name == "target" or name.startswith(".")


def source_hash(kernel_dir: Path) -> str:
    """CRC-32 over each source file's relative path and its text with CRLF read as
    LF, in byte order of path."""
    files: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(kernel_dir):
        dirnames[:] = [d for d in dirnames if not _skipped_dir(d)]
        rel_dir = Path(dirpath).relative_to(kernel_dir).as_posix()
        for name in filenames:
            if _hashed_name(name):
                rel = name if rel_dir == "." else f"{rel_dir}/{name}"
                files.append((rel, os.path.join(dirpath, name)))
    files.sort(key=lambda f: f[0].encode())

    crc = 0
    for rel, path in files:
        with open(path, "rb") as fh:
            text = fh.read().replace(b"\r\n", b"\n")
        crc = zlib.crc32(rel.encode() + b"\0" + text + b"\0", crc)
    return f"{crc:08x}"


def rebuild_command(kernel_dir: Path) -> str:
    """PowerShell that rebuilds the kernel into the running environment."""
    return f'& "{sys.executable}" -m pip install --force-reinstall --no-deps "{kernel_dir / "py"}"'


def check(module: ModuleType, kernel_dir: Path = KERNEL_DIR) -> None:
    """Raise StaleKernelError unless ``module`` was built from ``kernel_dir``'s
    sources. Without a ``kernel/`` dir (an install outside the repo) there is
    nothing to compare against."""
    if not kernel_dir.is_dir():
        return
    built = getattr(module, "SOURCE_HASH", None)
    current = source_hash(kernel_dir)
    if built == current:
        return
    built_desc = f"sources hashing to {built}" if built else "sources from before builds were stamped"
    raise StaleKernelError(
        f"The scoring kernel in {sys.prefix} is stale: it was built from {built_desc}, "
        f"but {kernel_dir} hashes to {current}. Rebuild it into that environment "
        f"(PowerShell):\n    {rebuild_command(kernel_dir)}\n"
        "Stop any learning run or stream using it first (docs/installation.md, 'Build the scoring kernel')."
    )
