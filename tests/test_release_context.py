"""The production build uses an explicit allowlist, including every Python module."""

from pathlib import Path


def test_runtime_modules_in_build_context():
    root = Path(__file__).resolve().parents[1]
    rules = (root / ".dockerignore").read_text().splitlines()
    included = {line[1:] for line in rules if line.startswith("!src/")}
    modules = {
        file.relative_to(root).as_posix()
        for file in (root / "src/podmemory").rglob("*.py")
    }
    assert not modules - included


def test_runtime_scripts_in_build_context():
    root = Path(__file__).resolve().parents[1]
    rules = (root / ".dockerignore").read_text().splitlines()
    for name in ("whisper-worker.js", "usage.js"):
        assert f"!src/podmemory/static/{name}" in rules
