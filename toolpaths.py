# Utility to standardize tool paths, LLVM pin checks, and git provenance for mlir-memattr.

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


LLVM_PIN_COMMIT = "4434dabb69916856b824f68a64b029c67175e532"

ROOT = Path(__file__).resolve().parent


class ToolError(RuntimeError):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    path: Path
    sha256: str


_LLVM       = ("LLVM_BUILD", Path.home() / "dev/llvm-project/build")
_INSTRUMENT = ("INSTRUMENT_BUILD", ROOT / "build")

# name -> (env var, default build dir, relative bin path)
_TOOLS = {
    "prediction-opt": (*_INSTRUMENT, "bin/prediction-opt"),
    "attrib-opt":     (*_INSTRUMENT, "bin/attrib-opt"),
    "mlir-opt":       (*_LLVM, "bin/mlir-opt"),
}


def check_llvm_pin(build: Path) -> None:
    vcs = build / "include/llvm/Support/VCSRevision.h"
    if not vcs.is_file():
        raise ToolError(f"missing {vcs}; is LLVM_BUILD={build} an LLVM build dir?")
    match = re.search(r'#define LLVM_REVISION "([0-9a-f]+)"', vcs.read_text())
    if not match or match.group(1) != LLVM_PIN_COMMIT:
        got = match.group(1) if match else "?"
        raise ToolError(f"LLVM build {build} is at {got}, pin is {LLVM_PIN_COMMIT}")


def _build_dir(env: str | None, default: Path) -> Path:
    if env and env in os.environ:
        return Path(os.environ[env])
    return default


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(name: str) -> Tool:
    if name not in _TOOLS:
        raise ToolError(f"unknown tool '{name}'; known: {', '.join(_TOOLS)}")
    env, default, rel = _TOOLS[name]
    build = _build_dir(env, default)
    path = (build / rel).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        where = f"{env}={build}" if env else "fixed path"
        raise ToolError(f"missing or not executable: {path} ({where})")
    if env == "LLVM_BUILD":
        check_llvm_pin(build)
    return Tool(name=name, path=path, sha256=sha256_file(path))


def git_state(repo: Path = ROOT, *, allow_dirty: bool = False) -> dict:
    """Record commit, exact tag (if any), and dirty status for a git repo."""
    def _git(*args: str) -> str:
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else ""

    commit = _git("rev-parse", "HEAD")
    tag = _git("describe", "--tags", "--exact-match") or None
    dirty = bool(_git("status", "--porcelain")) or not bool(commit)
    if not commit and not allow_dirty:
        raise ToolError(
            f"{repo} is not a git repository or has no HEAD commit (cannot verify provenance; pass --allow-dirty for dev)"
        )
    if dirty and not allow_dirty:
        raise ToolError(
            f"git repository {repo} has uncommitted changes (commit before running, or pass --allow-dirty)"
        )
    return {"commit": commit or None, "tag": tag, "dirty": dirty}


if __name__ == "__main__":
    out, failed = {}, False
    for tool_name in _TOOLS:
        try:
            tool = resolve(tool_name)
            out[tool_name] = {"path": str(tool.path), "sha256": tool.sha256}
        except ToolError as exc:
            out[tool_name] = {"error": str(exc)}
            failed = True
    print(json.dumps(out, indent=2))
    raise SystemExit(1 if failed else 0)
