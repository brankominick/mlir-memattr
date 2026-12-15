"""Run instrument validation across kernels and layout presets and write a batch report.

Run from repo root:
    python -m validation.harness.run [--kernel NAME]... [--layout NAME]... [--results DIR] [--allow-dirty]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import toolpaths
from . import artifacts
from . import checks, ir, report
from pipeline import optgen

VALIDATION = Path(__file__).resolve().parent.parent
KERNELS = VALIDATION / "kernels"
RESULTS = VALIDATION / "results"
EXPECTED_SUFFIX = ".expected.json"
PROBE_INPUT = b"module {\n}\n"
TIMEOUT_S = 600


def _rel(path: Path) -> str:
    resolved = path.resolve()
    return str(resolved.relative_to(toolpaths.ROOT)) if resolved.is_relative_to(toolpaths.ROOT) else str(resolved)


def _invoke(argv: list[str], cwd: Path, stdin: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=cwd, input=stdin, capture_output=True, timeout=TIMEOUT_S)


def _write(path: Path, data: bytes | str) -> None:
    mode = "xb" if isinstance(data, bytes) else "x"
    with open(path, mode) as file_handle:
        file_handle.write(data)


def _seal(run_dir: Path) -> None:
    for dirpath, _dirnames, filenames in os.walk(run_dir, topdown=False):
        for filename in filenames:
            os.chmod(os.path.join(dirpath, filename), 0o444)
        os.chmod(dirpath, 0o555)


def run_one(kernel: Path, layout: str, run_dir: Path, tools: dict, cfg: dict, timestamp: str,
            repo_state: dict | None = None) -> dict:
    expected_path = kernel.with_name(kernel.stem + EXPECTED_SUFFIX)
    expected = json.loads(expected_path.read_text())
    chain = bool(expected["prediction_options"]["follow_slice_chain"])
    mlir_opt, pred, attrib = tools["mlir-opt"], tools["prediction-opt"], tools["attrib-opt"]

    run_dir.mkdir()
    (run_dir / artifacts.KERNEL_DIR).mkdir()
    shutil.copyfile(kernel, run_dir / artifacts.KERNEL_DIR / kernel.name)
    shutil.copyfile(expected_path, run_dir / artifacts.KERNEL_DIR / expected_path.name)
    manifest = {
        "schema": "validation.manifest/v1",
        "timestamp_utc": timestamp,
        "repo": repo_state or toolpaths.git_state(allow_dirty=True),
        "kernel": {"name": kernel.name, "source": _rel(kernel), "sha256": artifacts.sha256_file(kernel),
                   "expected": _rel(expected_path), "expected_sha256": artifacts.sha256_file(expected_path)},
        "layout": layout,
        "pin": {"options_yaml": optgen.pin_commit(cfg), "toolpaths": toolpaths.LLVM_PIN_COMMIT},
        "options_yaml": {"path": _rel(optgen.CONFIG), "sha256": artifacts.sha256_file(optgen.CONFIG)},
        "tools": {
            tool_name: {"path": str(tool.path), "sha256": tool.sha256}
            for tool_name, tool in tools.items()
        },
        "working_directory": "the run directory; paths in argv are relative to it",
    }

    # 1. pre-bufferization
    pre = optgen.pre_bufferization(cfg)
    argv = [str(mlir_opt.path), f"{artifacts.KERNEL_DIR}/{kernel.name}", f"--pass-pipeline={pre}",
            *ir.PRINT_FLAGS, "-o", artifacts.FROZEN]
    pre_proc = _invoke(argv, run_dir)
    _write(run_dir / "frozen.stderr", pre_proc.stderr)
    manifest["pre_bufferization"] = {"pipeline": pre, "argv": argv, "exit_code": pre_proc.returncode}
    manifest["frozen_sha256"] = artifacts.sha256_file(run_dir / artifacts.FROZEN)

    if manifest["frozen_sha256"] is not None:
        # 2. prediction, on its own copy of the input, before outcome/ exists
        (run_dir / artifacts.PREDICTION_INPUTS).mkdir(parents=True)
        inp = f"{artifacts.PREDICTION_INPUTS}/{artifacts.FROZEN}"
        shutil.copyfile(run_dir / artifacts.FROZEN, run_dir / inp)
        _write(run_dir / artifacts.PREDICTION_INPUT_LIST, f"{artifacts.sha256_file(run_dir / inp)}  {inp}\n")
        options = f"snapshot-file={artifacts.SNAPSHOT}" + (f" {checks.SLICE_CHAIN_OPTION}" if chain else "")
        argv_snap = [str(pred.path), inp, f"-{checks.SNAPSHOT_PASS}={options}", *ir.PRINT_FLAGS, "-o", artifacts.ECHO]
        argv_rt = [str(pred.path), inp, *ir.PRINT_FLAGS, "-o", artifacts.ROUNDTRIP]
        _write(run_dir / artifacts.PREDICTION_ARGV, "\n".join(argv_snap) + "\n")
        before = artifacts.sha256_file(run_dir / inp)
        outcome_before = (run_dir / artifacts.OUTCOME).exists()
        snap_proc = _invoke(argv_snap, run_dir)
        _write(run_dir / artifacts.PREDICTION / "echo.stderr", snap_proc.stderr)
        roundtrip_proc = _invoke(argv_rt, run_dir)
        _write(run_dir / artifacts.PREDICTION / "roundtrip.stderr", roundtrip_proc.stderr)
        manifest["prediction"] = {
            "argv": argv_snap, "exit_code": snap_proc.returncode,
            "roundtrip_argv": argv_rt, "roundtrip_exit_code": roundtrip_proc.returncode,
            "options": {"follow_slice_chain": chain},
            "input_sha256_before": before, "input_sha256_after": artifacts.sha256_file(run_dir / inp),
            "outcome_dir_present": {"before": outcome_before, "after": (run_dir / artifacts.OUTCOME).exists()},
        }

        # 3. outcome runs
        (run_dir / artifacts.OUTCOME).mkdir()
        manifest["outcome"] = {"output_dir": artifacts.OUTCOME}
        for run, key in artifacts.RUN_KEYS.items():
            _write(run_dir / artifacts.outcome_file(run, "opts"), optgen.options(cfg, layout, run) + "\n")
            argv = [str(mlir_opt.path), artifacts.FROZEN,
                    f"--pass-pipeline=builtin.module({optgen.pass_spec(cfg, layout, run)})",
                    "-mlir-pass-statistics", "-mlir-pass-statistics-display=list",
                    *ir.PRINT_FLAGS, "-o", artifacts.outcome_file(run, "mlir")]
            manifest["outcome"][f"{key}_input_sha256"] = artifacts.sha256_file(run_dir / artifacts.FROZEN)
            outcome_proc = _invoke(argv, run_dir)
            _write(run_dir / artifacts.outcome_file(run, "stderr"), outcome_proc.stderr)
            manifest["outcome"][f"{key}_argv"] = argv
            manifest["outcome"][f"{key}_exit_code"] = outcome_proc.returncode

        # 3b. attrib-opt observer cross-check against prediction-opt and full one-shot-bufferize
        (run_dir / artifacts.ATTRIB).mkdir()
        full_spec = optgen.pass_spec(cfg, layout, "full")
        argv_attrib = [
            str(attrib.path), artifacts.FROZEN,
            "--pass-pipeline=builtin.module(cse)",
            "--attrib-probe=true",
            f"--attrib-probe-pipeline={full_spec}",
            f"--attrib-follow-slice-chain={'true' if chain else 'false'}",
            f"--attrib-out={artifacts.ATTRIB_RECORDS}",
            *ir.PRINT_FLAGS, "-o", artifacts.ATTRIB_OUT,
        ]
        attrib_proc = _invoke(argv_attrib, run_dir)
        _write(run_dir / artifacts.ATTRIB_STDERR, attrib_proc.stderr)
        manifest["attrib"] = {
            "argv": argv_attrib, "exit_code": attrib_proc.returncode,
            "follow_slice_chain": chain, "probe_pipeline": full_spec,
        }

    # 4. separation probe and its control: stdin in, stdout captured, nothing written
    for key, tool in (("separation_probe", pred), ("separation_probe_control", mlir_opt)):
        argv = [str(tool.path), "-", "-one-shot-bufferize", "-o", "-"]
        probe_proc = _invoke(argv, run_dir, stdin=PROBE_INPUT)
        manifest[key] = {"argv": argv, "exit_code": probe_proc.returncode,
                         "stdout": probe_proc.stdout.decode(errors="replace"),
                         "stderr": probe_proc.stderr.decode(errors="replace")}

    # 5. manifest, then everything the checks derive from it
    _write(run_dir / artifacts.MANIFEST, json.dumps(manifest, indent=2) + "\n")
    run_data = artifacts.load(run_dir, cfg)
    results = checks.run_all(run_data)
    passed = all(result.passed for result in results)
    _write(run_dir / artifacts.CHECKS, json.dumps({"schema": "validation.checks/v1", "run": run_dir.name,
                                                   "passed": passed,
                                                   "results": [result.to_json() for result in results]},
                                                  indent=2) + "\n")
    records = checks.linkage_records(run_data) if run_data.snapshot is not None else []
    _write(run_dir / artifacts.LINKAGE, json.dumps({"schema": "validation.linkage/v1", "run": run_dir.name,
                                                    "layout": layout, "records": records}, indent=2) + "\n")
    _seal(run_dir)
    return {"run": run_dir.name, "passed": passed,
            "failed": [result.name for result in results if not result.passed]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", action="append", help="kernel file name or stem; default: every kernel")
    parser.add_argument("--layout", action="append", help="layout preset; default: every preset in options.yaml")
    parser.add_argument("--results", type=Path, default=RESULTS, help="directory for run directories and the report")
    parser.add_argument("--allow-dirty", action="store_true", help="allow running on a dirty git working tree")
    args = parser.parse_args()

    try:
        repo_state = toolpaths.git_state(allow_dirty=args.allow_dirty)
    except toolpaths.ToolError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2

    cfg = optgen.load()
    layouts = args.layout or optgen.layouts(cfg)
    unknown = sorted(set(layouts) - set(optgen.layouts(cfg)))
    if unknown:
        parser.error(f"unknown layout(s) {unknown}; options.yaml has {optgen.layouts(cfg)}")
    kernels = sorted(KERNELS.glob("*.mlir"))
    if args.kernel:
        kernels = [
            kernel_path for kernel_path in kernels
            if kernel_path.name in args.kernel or kernel_path.stem in args.kernel
        ]
        missing = (
            set(args.kernel)
            - {kernel_path.name for kernel_path in kernels}
            - {kernel_path.stem for kernel_path in kernels}
        )
        if missing:
            parser.error(f"no kernel named {sorted(missing)} in {KERNELS}")
    for kernel_path in kernels:
        if not kernel_path.with_name(kernel_path.stem + EXPECTED_SUFFIX).is_file():
            parser.error(f"{kernel_path.name} has no {kernel_path.stem + EXPECTED_SUFFIX} beside it")

    tools = {tool_name: toolpaths.resolve(tool_name) for tool_name in ("prediction-opt", "attrib-opt", "mlir-opt")}
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.results.mkdir(parents=True, exist_ok=True)
    summaries = []
    run_dirs = []
    for kernel in kernels:
        for layout in layouts:
            run_dir = args.results / f"{timestamp}-{kernel.stem}-{layout}"
            summary = run_one(kernel, layout, run_dir, tools, cfg, timestamp, repo_state=repo_state)
            summaries.append(summary)
            run_dirs.append(run_dir)
            status = "PASS" if summary["passed"] else "FAIL " + ", ".join(summary["failed"])
            print(f"{summary['run']}: {status}")
    rep = report.write(args.results, timestamp, run_dirs, layouts)
    print(f"report: {_rel(args.results / rep['file'])}.{{json,md}}: {'PASS' if rep['passed'] else 'FAIL'}")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
