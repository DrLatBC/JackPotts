"""The import check that refuses a kernel built from other sources than the repo's."""

import sys
from types import SimpleNamespace

import pytest

from balatro_bot.domain.scoring import kernel_source
from balatro_bot.domain.scoring.kernel_source import StaleKernelError, check, source_hash


@pytest.fixture
def kernel_dir(tmp_path):
    root = tmp_path / "kernel"
    (root / "core" / "src").mkdir(parents=True)
    (root / "py" / "src").mkdir(parents=True)
    (root / "Cargo.toml").write_bytes(b'[workspace]\nmembers = ["core", "py"]\n')
    (root / "core" / "src" / "lib.rs").write_bytes(b"pub fn score() -> u32 {\n    1\n}\n")
    (root / "py" / "src" / "lib.rs").write_bytes(b"use core;\n")
    (root / "py" / "build.rs").write_bytes(b"fn main() {}\n")
    return root


def test_matching_build_passes(kernel_dir):
    check(SimpleNamespace(SOURCE_HASH=source_hash(kernel_dir)), kernel_dir)


def test_mismatch_names_environment_and_rebuild_command(kernel_dir):
    built = source_hash(kernel_dir)
    (kernel_dir / "core" / "src" / "lib.rs").write_bytes(b"pub fn score() -> u32 {\n    2\n}\n")
    with pytest.raises(StaleKernelError) as err:
        check(SimpleNamespace(SOURCE_HASH=built), kernel_dir)
    message = str(err.value)
    assert sys.prefix in message
    assert str(kernel_dir) in message
    assert built in message and source_hash(kernel_dir) in message
    assert f'"{sys.executable}" -m pip install --force-reinstall --no-deps "{kernel_dir / "py"}"' in message


def test_unstamped_build_is_stale(kernel_dir):
    with pytest.raises(StaleKernelError, match="before builds were stamped"):
        check(SimpleNamespace(), kernel_dir)


def test_no_kernel_sources_skips_check(tmp_path):
    check(SimpleNamespace(), tmp_path / "kernel")


def test_line_endings_do_not_change_the_hash(kernel_dir):
    lf = source_hash(kernel_dir)
    for path in kernel_dir.rglob("*"):
        if path.is_file():
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert source_hash(kernel_dir) == lf


def test_only_sources_count(kernel_dir):
    before = source_hash(kernel_dir)
    (kernel_dir / "target" / "release").mkdir(parents=True)
    (kernel_dir / "target" / "release" / "lib.rs").write_bytes(b"generated\n")
    (kernel_dir / "py" / "README.md").write_bytes(b"notes\n")
    assert source_hash(kernel_dir) == before
    (kernel_dir / "core" / "src" / "new.rs").write_bytes(b"\n")
    assert source_hash(kernel_dir) != before


def test_installed_kernel_matches_repo_sources():
    """Fails when this environment's kernel was built before the last change under kernel/."""
    kernel = pytest.importorskip("jackpotts_kernel")
    if not kernel_source.KERNEL_DIR.is_dir():
        pytest.skip("no kernel/ sources next to this checkout")
    assert getattr(kernel, "SOURCE_HASH", None) == source_hash(kernel_source.KERNEL_DIR)
