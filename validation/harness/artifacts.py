"""Validation run directory layout and artifact loader.

Each run directory contains MANIFEST.json, kernel/, frozen.mlir, prediction/,
outcome/, checks.json, and linkage.json. Invocations run with the run directory
as cwd so argv paths are relative to it.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

MANIFEST = "MANIFEST.json"
CHECKS = "checks.json"
LINKAGE = "linkage.json"
KERNEL_DIR = "kernel"
FROZEN = "frozen.mlir"
PREDICTION = "prediction"
PREDICTION_INPUTS = "prediction/inputs"
PREDICTION_ARGV = "prediction/argv.txt"
PREDICTION_INPUT_LIST = "prediction/inputs.txt"
SNAPSHOT = "prediction/snapshot.json"
ECHO = "prediction/echo.mlir"
ROUNDTRIP = "prediction/roundtrip.mlir"
OUTCOME = "outcome"
ATTRIB = "attrib"
ATTRIB_RECORDS = "attrib/records.jsonl"
ATTRIB_STDERR = "attrib/stderr.txt"
ATTRIB_OUT = "attrib/out.mlir"
# The outcome run labels are pipeline.optgen.RUNS; JSON keys use the underscore form.
RUN_KEYS = {"analysis-only": "analysis_only", "full": "full"}


def outcome_file(run: str, ext: str) -> str:
    return f"{OUTCOME}/{run}.{ext}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str | None:
    return sha256_bytes(path.read_bytes()) if path.is_file() else None


@dataclass(frozen=True)
class RunData:
    name: str
    layout: str
    config: dict                 # pipeline.optgen.load() at check time
    manifest: dict
    expected: dict | None
    snapshot: dict | None
    frozen: str | None
    echo: bytes | None
    roundtrip: bytes | None
    prediction_argv: tuple
    input_listing: tuple         # ((sha256, path), ...)
    input_hashes: dict           # listed path -> sha256 of that file now (None if missing)
    outcome: dict                # run label -> {"mlir": str|None, "stderr": str|None, "opts": str|None}
    attrib_records: tuple | None = None  # parsed JSONL lines [header, *records] from attrib-opt


def _text(path: Path) -> str | None:
    return path.read_text() if path.is_file() else None


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def _jsonl(path: Path) -> tuple | None:
    if not path.is_file():
        return None
    return tuple(json.loads(line) for line in path.read_text().splitlines() if line.strip())


def load(run_dir: Path, config: dict) -> RunData:
    manifest = _json(run_dir / MANIFEST) or {}
    kernel = manifest.get("kernel", {}).get("name", "")
    argv_text = _text(run_dir / PREDICTION_ARGV)
    listing = []
    for line in (_text(run_dir / PREDICTION_INPUT_LIST) or "").splitlines():
        sha, _, path = line.partition("  ")
        listing.append((sha, path))
    outcome = {}
    for run in RUN_KEYS:
        outcome[run] = {ext: _text(run_dir / outcome_file(run, ext)) for ext in ("mlir", "stderr", "opts")}
    echo_path, roundtrip_path = run_dir / ECHO, run_dir / ROUNDTRIP
    return RunData(
        name=run_dir.name,
        layout=manifest.get("layout", ""),
        config=config,
        manifest=manifest,
        expected=_json(run_dir / KERNEL_DIR / f"{Path(kernel).stem}.expected.json") if kernel else None,
        snapshot=_json(run_dir / SNAPSHOT),
        frozen=_text(run_dir / FROZEN),
        echo=echo_path.read_bytes() if echo_path.is_file() else None,
        roundtrip=roundtrip_path.read_bytes() if roundtrip_path.is_file() else None,
        prediction_argv=tuple(argv_text.splitlines()) if argv_text is not None else (),
        input_listing=tuple(listing),
        input_hashes={path: sha256_file(run_dir / path) for _, path in listing},
        outcome=outcome,
        attrib_records=_jsonl(run_dir / ATTRIB_RECORDS),
    )
