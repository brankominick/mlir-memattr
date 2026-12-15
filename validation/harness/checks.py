"""Validation checks and paired negative controls over recorded RunData artifacts.

Check groups:
  1         prediction/outcome process, input, and read-only separation
  2         outcome readouts present and parseable
  3         analysis-only and full runs differ only by delta and agree
  4         operand-identity join holds
  5         dynamic strides routed to indeterminate
  6         outcome reads the exact frozen IR that prediction read
  7         sliced operands use follow-slice-chain
  8         scored predictions agree with realized contiguity; no model-error
  9         attrib-opt agrees with prediction-opt and stock one-shot-bufferize
  expected  prediction matches hand-derived expectations
  pin       options.yaml and toolpaths.py share the same LLVM commit
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import os
import re

from . import artifacts, ir, join, linkage
from pipeline import optgen, pass_statistics


class Result:
    def __init__(self, name: str, item: str):
        self.name: str = name
        self.item: str = item
        self.passed: bool | None = None
        self.evidence: list[str] = []
        self.failures: list[str] = []

    def evid(self, msg: str) -> None:
        self.evidence.append(msg)

    def fail(self, msg: str) -> None:
        self.failures.append(msg)

    def complete(self) -> Result:
        self.passed = not self.failures
        return self

    def to_json(self) -> dict:
        return {"check": self.name, "item": self.item, 
                "verdict": "PASS" if self.passed else "FAIL",
                "evidence": self.evidence, "failures": self.failures}


ITEMS = {
    "1": "prediction separate from the outcome",
    "2": "outcome readouts present",
    "3": "two outcome runs differ only by the delta and agree",
    "4": "operand join holds; a mis-join fails",
    "5": "dynamic strides routed to indeterminate",
    "6": "outcome reads the IR the prediction read",
    "7": "no map-only prediction on sliced operands",
    "8": "scored predictions agree with realized contiguity; no model-error",
    "9": "attrib-opt agrees with prediction-opt and stock one-shot-bufferize",
    "expected": "prediction equals hand-derived expectations",
    "pin": "options.yaml and toolpaths.py share the LLVM pin",
}
SNAPSHOT_PASS = "contiguity-snapshot"
SLICE_CHAIN_OPTION = "follow-slice-chain=true"
REFUSAL = "cannot run when an argument mentions bufferization"
# OneShotBufferizePass statistics at the pin: Bufferization/Transforms/Passes.td:471-478.
# The in-place and out-of-place counts come from the analysis both runs perform
# (getStatNumTensorInPlace/OutOfPlace, OneShotAnalysis.cpp:1325-1326), so they must agree.
# Allocations are counted while rewriting (Bufferize.cpp:228-232), which only the full run
# does, so num-buffer-alloc is required but not compared.
REQUIRED_STATS = ("num-tensor-in-place", "num-tensor-out-of-place", "num-buffer-alloc")
AGREEING_STATS = ("num-tensor-in-place", "num-tensor-out-of-place")
SCHEMA = {False: "prediction.snapshot/v1", True: "prediction.snapshot/v2"}
MODULES = ("frozen", "analysis_only", "full")


# Shared readers

@functools.lru_cache(maxsize=64)
def _parse(text: str) -> ir.Op:
    return ir.parse(text)


def modules(run_data: artifacts.RunData, texts: dict | None = None) -> tuple[dict, list[str]]:
    """Parsed frozen, analysis-only and full IR (None where missing or unreadable)."""
    src = {"frozen": run_data.frozen, "analysis_only": run_data.outcome["analysis-only"]["mlir"],
           "full": run_data.outcome["full"]["mlir"]}
    src.update(texts or {})
    out, errors = {}, []
    for key in MODULES:
        out[key] = None
        if src[key] is None:
            errors.append(f"{key}: file missing")
            continue
        try:
            out[key] = _parse(src[key])
        except ir.IRError as exc:
            errors.append(f"{key}: {exc}")
    return out, errors


def linkage_records(run_data: artifacts.RunData) -> list[dict]:
    mods, _ = modules(run_data)
    pairs, _ = join.tag_join(run_data.snapshot, mods)
    return linkage.records(run_data.snapshot, pairs)


def _stats(text: str | None) -> dict[str, int]:
    return pass_statistics.require(pass_statistics.parse(text or ""), pass_statistics.ONE_SHOT_BUFFERIZE,
                                   REQUIRED_STATS)


def _under(path: str, directory: str) -> bool:
    norm = os.path.normpath(path)
    return not os.path.isabs(norm) and (norm == directory or norm.startswith(directory + "/"))


def _argv_paths(argv) -> tuple[list[str], list[str]]:
    """(inputs, outputs) named by a prediction-opt argv: positional inputs; the -o value
    and snapshot-file= value are outputs."""
    inputs = []
    outputs = []
    idx = 1
    while idx < len(argv):
        token = argv[idx]
        if token == "-o" and idx + 1 < len(argv):
            outputs.append(argv[idx + 1])
            idx += 2
            continue
        if token.startswith("-"):
            match = re.search(r"snapshot-file=(\S+)", token)
            if match:
                outputs.append(match.group(1))
        else:
            inputs.append(token)
        idx += 1
    return inputs, outputs


# Checks

def check_pin(result: Result, run_data: artifacts.RunData) -> None:
    pin = run_data.manifest.get("pin", {})
    result.evid(f"options.yaml pin.commit {pin.get('options_yaml')}; "
                f"toolpaths.LLVM_PIN_COMMIT {pin.get('toolpaths')}")
    if not pin.get("toolpaths") or pin.get("options_yaml") != pin.get("toolpaths"):
        result.fail("pipeline/options.yaml pin.commit differs from toolpaths.LLVM_PIN_COMMIT")


OP_FIELDS = ("op_name", "iterator_types", "innermost_dim")


def expected_problems(snap: dict, exp: dict) -> list[str]:
    out = []
    chain = bool(exp["prediction_options"]["follow_slice_chain"])
    if bool(snap.get("follow_slice_chain", False)) != chain:
        out.append(f"follow_slice_chain is {snap.get('follow_slice_chain', False)}; expected {chain}")
    if snap.get("schema") != SCHEMA[chain]:
        out.append(f"schema {snap.get('schema')}; expected {SCHEMA[chain]}")
    snap_ops = {}
    for op in snap["ops"]:
        if op["loc"] in snap_ops:
            out.append(f"two snapshot ops at {op['loc']}")
        snap_ops[op["loc"]] = op
    exp_ops = {op["loc"]: op for op in exp["ops"]}
    for loc in sorted(set(snap_ops) | set(exp_ops)):
        if loc not in exp_ops:
            out.append(f"op {loc}: in the snapshot, not expected")
            continue
        if loc not in snap_ops:
            out.append(f"op {loc}: expected, not in the snapshot")
            continue
        snap_op = snap_ops[loc]
        exp_op = exp_ops[loc]
        for field in OP_FIELDS:
            if snap_op.get(field) != exp_op[field]:
                out.append(f"{loc} {field}: {snap_op.get(field)!r}; expected {exp_op[field]!r}")
        if snap_op["soda_baseline"].get("intensity") != exp_op["soda_intensity"]:
            out.append(
                f"{loc} SODA intensity {snap_op['soda_baseline'].get('intensity')}; "
                f"expected {exp_op['soda_intensity']}"
            )
        snap_opds = {operand["operand_number"]: operand for operand in snap_op["operands"]}
        exp_opds = {operand["operand_number"]: operand for operand in exp_op["operands"]}
        for opd_num in sorted(set(snap_opds) | set(exp_opds)):
            if opd_num not in exp_opds:
                out.append(f"{loc} operand {opd_num}: not expected")
                continue
            if opd_num not in snap_opds:
                out.append(f"{loc} operand {opd_num}: missing from the snapshot")
                continue
            for key, want in exp_opds[opd_num].items():
                if key != "derivation" and snap_opds[opd_num].get(key) != want:
                    out.append(f"{loc} operand {opd_num} {key}: {snap_opds[opd_num].get(key)!r}; expected {want!r}")
    return out


def check_expected(result: Result, run_data: artifacts.RunData, expected: dict | None = None) -> None:
    exp = run_data.expected if expected is None else expected
    if exp is None or run_data.snapshot is None:
        result.fail("missing " + ("expectations" if exp is None else "snapshot"))
        return
    for problem in expected_problems(run_data.snapshot, exp):
        result.fail(problem)
    for op in run_data.snapshot["ops"]:
        for operand in op["operands"]:
            result.evid(f"{op['loc']} operand {operand['operand_number']} ({operand['tag']}): {operand['verdict']}, "
                        f"innermost coeff {operand['innermost_coeff']}")


def check_separate(result: Result, run_data: artifacts.RunData, argv: tuple | None = None) -> None:
    tools = run_data.manifest.get("tools", {})
    pred_path = tools.get("prediction-opt", {}).get("path")
    opt_path = tools.get("mlir-opt", {}).get("path")
    if not pred_path or not opt_path or pred_path == opt_path:
        result.fail(f"prediction tool {pred_path} and outcome tool {opt_path} are not two binaries")
    invocations = {
        "snapshot": list(run_data.prediction_argv if argv is None else argv),
        "roundtrip": run_data.manifest.get("prediction", {}).get("roundtrip_argv", []),
        "separation probe": run_data.manifest.get("separation_probe", {}).get("argv", []),
    }
    for name, inv_argv in invocations.items():
        if not inv_argv or inv_argv[0] != pred_path:
            result.fail(f"{name} invocation does not run prediction-opt: {inv_argv[:1]}")
        hits = [token for token in inv_argv[1:] if "bufferiz" in token]
        if hits and name != "separation probe":
            result.fail(f"{name} invocation mentions bufferization: {hits}")
    for run, key in artifacts.RUN_KEYS.items():
        inv_argv = run_data.manifest.get("outcome", {}).get(f"{key}_argv", [])
        if not inv_argv or inv_argv[0] != opt_path:
            result.fail(f"{run} invocation does not run mlir-opt: {inv_argv[:1]}")
        hits = [token for token in inv_argv[1:] if SNAPSHOT_PASS in token]
        if hits:
            result.fail(f"{run} invocation runs the prediction pass: {hits}")
    result.evid(f"prediction: {pred_path}, own invocations for snapshot and roundtrip; "
                f"outcome: {opt_path}, one invocation per run")


def check_refusal(result: Result, run_data: artifacts.RunData, probe: dict | None = None) -> None:
    probe_rec = run_data.manifest.get("separation_probe") if probe is None else probe
    if not probe_rec:
        result.fail("no separation probe recorded")
        return
    result.evid(f"{os.path.basename(probe_rec['argv'][0])} {' '.join(probe_rec['argv'][1:])} -> exit {probe_rec['exit_code']}")
    if probe_rec["exit_code"] == 0:
        result.fail("exit 0: the binary accepted a bufferization pass")
    if REFUSAL not in probe_rec["stderr"]:
        result.fail(f"stderr lacks the refusal {REFUSAL!r}: {probe_rec['stderr'][:200]!r}")
    if probe_rec["stdout"].strip():
        result.fail("the binary printed IR")


def check_inputs(result: Result, run_data: artifacts.RunData, argv: tuple | None = None) -> None:
    listing = {path: sha for sha, path in run_data.input_listing}
    if not listing:
        result.fail("prediction/inputs.txt lists nothing")
    invocations = {"snapshot": list(run_data.prediction_argv if argv is None else argv),
                   "roundtrip": run_data.manifest.get("prediction", {}).get("roundtrip_argv", [])}
    for name, inv_argv in invocations.items():
        inputs, outputs = _argv_paths(inv_argv)
        if not inputs:
            result.fail(f"{name}: no input file in argv")
        for path in inputs:
            if path not in listing:
                result.fail(f"{name} reads {path}, which prediction/inputs.txt does not list")
        for path in inputs + outputs:
            if _under(path, artifacts.OUTCOME):
                result.fail(f"{name} names {path}, inside the outcome directory")
            elif not _under(path, artifacts.PREDICTION):
                result.fail(f"{name} names {path}, outside prediction/")
    for path, sha in listing.items():
        if not _under(path, artifacts.PREDICTION_INPUTS):
            result.fail(f"listed input {path} is outside {artifacts.PREDICTION_INPUTS}/")
        if run_data.input_hashes.get(path) != sha:
            result.fail(f"listed input {path}: sha256 {run_data.input_hashes.get(path)} now, {sha} listed")
    result.evid(f"input set {sorted(listing)}; every path in both argvs is under prediction/")


def check_sealed(result: Result, run_data: artifacts.RunData, record: dict | None = None) -> None:
    rec = run_data.manifest.get("prediction", {}).get("outcome_dir_present") if record is None else record
    rec = rec or {}
    result.evid(f"outcome/ existed before the prediction ran: {rec.get('before')}; after it exited: {rec.get('after')}")
    if rec.get("before") is not False or rec.get("after") is not False:
        result.fail("the outcome directory existed while the prediction ran")


def _first_diff_byte(lhs: bytes, rhs: bytes) -> int:
    for idx, (left_byte, right_byte) in enumerate(zip(lhs, rhs)):
        if left_byte != right_byte:
            return idx
    return min(len(lhs), len(rhs))


def check_read_only(result: Result, run_data: artifacts.RunData, echo: bytes | None = None) -> None:
    pred_manifest = run_data.manifest.get("prediction", {})
    before = pred_manifest.get("input_sha256_before")
    after = pred_manifest.get("input_sha256_after")
    frozen = run_data.manifest.get("frozen_sha256")
    result.evid(f"prediction input sha256 before {before}, after {after}; frozen.mlir {frozen}")
    if not before or before != after:
        result.fail("the prediction's input changed while it ran")
    if before != frozen:
        result.fail("the prediction's input is not frozen.mlir")
    for key in ("exit_code", "roundtrip_exit_code"):
        if pred_manifest.get(key) != 0:
            result.fail(f"prediction {key} {pred_manifest.get(key)}")
    echo_bytes = run_data.echo if echo is None else echo
    if echo_bytes is None or run_data.roundtrip is None:
        result.fail("echo.mlir or roundtrip.mlir is missing")
    elif echo_bytes != run_data.roundtrip:
        diff_pos = _first_diff_byte(echo_bytes, run_data.roundtrip)
        result.fail(f"echo.mlir and roundtrip.mlir differ from byte {diff_pos}: the snapshot pass changed the IR")
    else:
        result.evid(f"echo.mlir == roundtrip.mlir ({len(echo_bytes)} bytes)")


def check_readouts(result: Result, run_data: artifacts.RunData, texts: dict | None = None) -> None:
    outcome_manifest = run_data.manifest.get("outcome", {})
    for run, key in artifacts.RUN_KEYS.items():
        if outcome_manifest.get(f"{key}_exit_code") != 0:
            result.fail(f"{run} run exited {outcome_manifest.get(f'{key}_exit_code')}")
        try:
            result.evid(f"{run} statistics: {_stats(run_data.outcome[run]['stderr'])}")
        except pass_statistics.StatisticsError as exc:
            result.fail(f"{run} statistics: {exc}")
    mods, errors = modules(run_data, texts)
    for err in errors:
        result.fail(err)
    if mods["analysis_only"] is not None:
        ops = join.tagged(mods["analysis_only"])
        if not ops:
            result.fail("analysis-only output has no tagged op")
        for ir_op in ops:
            raw = ir_op.op.attr(join.INPLACE_ATTR)
            if raw is None:
                result.fail(f"analysis-only {ir_op.loc}: no {join.INPLACE_ATTR}")
                continue
            vals = ir.string_array(raw)
            if len(vals) != len(ir_op.op.operands):
                result.fail(f"analysis-only {ir_op.loc}: {len(vals)} decisions for {len(ir_op.op.operands)} operands")
            for operand_idx, (decision, operand_type) in enumerate(zip(vals, ir_op.op.operand_types)):
                allowed = ("true", "false") if operand_type.startswith("tensor<") else ("none",)
                if decision not in allowed:
                    result.fail(f"analysis-only {ir_op.loc} operand {operand_idx} ({operand_type}): decision {decision!r}")
            result.evid(f"analysis-only {ir_op.loc}: {join.INPLACE_ATTR} = {vals}")
    if mods["full"] is not None:
        ops = join.tagged(mods["full"])
        if not ops:
            result.fail("full output has no tagged op")
        for ir_op in ops:
            for operand in ir_op.operands:
                if not operand.type.startswith("memref<"):
                    result.fail(f"full {ir_op.loc} operand {operand.index} is {operand.type}, not a memref")
            result.evid(f"full {ir_op.loc}: {[operand.type for operand in ir_op.operands]}")


def _pipeline_token(argv) -> str | None:
    hits = [token for token in argv if token.startswith("--pass-pipeline=")]
    return hits[0] if len(hits) == 1 else None


def _normalized(argv) -> list[str]:
    out, skip = [], False
    for token in argv:
        if skip:
            out.append("<output>")
            skip = False
        elif token == "-o":
            out.append(token)
            skip = True
        else:
            out.append("<pipeline>" if token.startswith("--pass-pipeline=") else token)
    return out


def check_options(result: Result, run_data: artifacts.RunData, opts: dict | None = None) -> None:
    run_opts = (
        {run: (run_data.outcome[run]["opts"] or "").strip() for run in artifacts.RUN_KEYS}
        if opts is None else opts
    )
    full_tokens = run_opts["full"].split()
    analysis_only_tokens = run_opts["analysis-only"].split()
    delta = optgen.delta_tokens(run_data.config)
    added_tokens = (
        analysis_only_tokens[len(full_tokens):]
        if analysis_only_tokens[:len(full_tokens)] == full_tokens
        else analysis_only_tokens
    )
    result.evid(f"full: {run_opts['full']!r}; analysis-only adds {added_tokens}")
    if analysis_only_tokens != full_tokens + delta:
        result.fail(
            f"analysis-only options {analysis_only_tokens} are not the full options "
            f"{full_tokens} plus the delta {delta}"
        )
    argvs = {
        run: run_data.manifest.get("outcome", {}).get(f"{key}_argv", [])
        for run, key in artifacts.RUN_KEYS.items()
    }
    for run in artifacts.RUN_KEYS:
        want = optgen.options(run_data.config, run_data.layout, run)
        if run_opts[run] != want:
            result.fail(f"{run}.opts {run_opts[run]!r}; options.yaml gives {want!r}")
        token = _pipeline_token(argvs[run])
        want_token = f"--pass-pipeline=builtin.module({optgen.pass_spec(run_data.config, run_data.layout, run)})"
        if token != want_token:
            result.fail(f"{run} pipeline {token!r}; expected {want_token!r}")
    if _normalized(argvs["analysis-only"]) != _normalized(argvs["full"]):
        result.fail("the two outcome argvs differ outside the pass pipeline and the output path")


def _root_problems(result: Result, pairs) -> None:
    for pair in pairs:
        analysis_only, full = pair.targets.get("analysis_only"), pair.targets.get("full")
        if not analysis_only or not full:
            result.fail(f"{pair.tag}: not found in both outcome runs")
            continue
        ao_root = join.analysis_only_root(analysis_only[0].func, analysis_only[0].op, analysis_only[1])
        full_root = join.full_root(full[0].func, full[0].op, full[1])
        result.evid(f"{pair.tag}: analysis-only {ao_root.kind} {ao_root.detail} via {list(ao_root.chain)}; "
                    f"full {full_root.kind} {full_root.detail} via {list(full_root.chain)}")
        if "unknown" in (ao_root.kind, full_root.kind):
            result.fail(f"{pair.tag}: cannot follow the operand to its buffer ({ao_root.detail}; {full_root.detail})")
        elif ao_root.key() != full_root.key():
            result.fail(f"{pair.tag}: analysis-only decides {ao_root.key()}, full realizes {full_root.key()}")


def check_agree(result: Result, run_data: artifacts.RunData, texts: dict | None = None) -> None:
    mods, errors = modules(run_data, texts)
    for err in errors:
        result.fail(err)
    pairs, problems = join.tag_join(run_data.snapshot, mods)
    for problem in problems:
        result.fail(problem)
    _root_problems(result, pairs)
    try:
        stats = {run: _stats(run_data.outcome[run]["stderr"]) for run in artifacts.RUN_KEYS}
    except pass_statistics.StatisticsError as exc:
        result.fail(f"statistics: {exc}")
        return
    for stat_key in AGREEING_STATS:
        if stats["analysis-only"][stat_key] != stats["full"][stat_key]:
            result.fail(f"{stat_key}: analysis-only {stats['analysis-only'][stat_key]}, full {stats['full'][stat_key]}")


def _swapped(pairs, first_idx: int, second_idx: int):
    out = []
    for pair in pairs:
        if pair.operand_number in (first_idx, second_idx):
            other = second_idx if pair.operand_number == first_idx else first_idx
            pair = dataclasses.replace(
                pair,
                targets={
                    mod_name: (target[0], other) if target else None
                    for mod_name, target in pair.targets.items()
                },
            )
        out.append(pair)
    return out


def check_join(result: Result, run_data: artifacts.RunData, swap: tuple | None = None) -> None:
    mods, errors = modules(run_data)
    for err in errors:
        result.fail(err)
    pairs, problems = join.tag_join(run_data.snapshot, mods)
    for problem in problems:
        result.fail(problem)
    if swap:
        pairs = _swapped(pairs, *swap)
    for pair in pairs:
        for problem in join.pair_problems(pair, run_data.snapshot):
            result.fail(problem)
    for name, module in mods.items():
        if module is not None and len(join.tagged(module)) != len(run_data.snapshot["ops"]):
            result.fail(f"{name}: {len(join.tagged(module))} tagged ops, snapshot has {len(run_data.snapshot['ops'])}")
    for op_idx, snap_op in enumerate(run_data.snapshot["ops"]):
        found_in = [
            mod_name for mod_name in MODULES
            if all(pair.targets.get(mod_name) for pair in pairs if pair.op_index == op_idx)
        ]
        result.evid(
            f"{snap_op['loc']}: tags {[operand['tag'] for operand in snap_op['operands']]} "
            f"found by attribute in {found_in}"
        )
        for name, module in mods.items():
            if module is None:
                continue
            structural = join.structural_mapping(snap_op, module)
            tag_map = {
                pair.operand_number: pair.targets[name][1]
                for pair in pairs
                if pair.op_index == op_idx and pair.targets.get(name)
            }
            if isinstance(structural, str):
                result.evid(f"{name} {snap_op['loc']}: structural matching undecidable ({structural})")
            elif structural != tag_map:
                result.fail(f"{name} {snap_op['loc']}: attribute join {tag_map} != structural match {structural}")
            else:
                result.evid(f"{name} {snap_op['loc']}: structural match (role, shape, map) agrees")


def check_routing(result: Result, run_data: artifacts.RunData, records: list | None = None) -> None:
    recs = linkage_records(run_data) if records is None else records
    if not recs:
        result.fail("no joined operands: there is nothing to route")
    indeterminate = 0
    for rec in recs:
        if rec["outcome_type"] is None:
            continue
        dynamic = linkage.depends_on_dynamic_stride(rec["outcome_type"], rec["indexing_map"], rec["innermost_dim"])
        if dynamic:
            indeterminate += 1
            if rec["scoring_status"] == "scored":
                result.fail(f"{rec['tag']}: scored although its innermost coefficient reads a dynamic stride "
                            f"({rec['outcome_type']})")
            if rec["prediction_verdict"] == "non-contiguous" and rec["resolution"] not in (
                    "indeterminate", "folded-away", "inserted-copy"):
                result.fail(f"{rec['tag']}: resolved {rec['resolution']} from a dynamic stride")
        elif rec["realized_coeff"] is None:
            result.fail(f"{rec['tag']}: routed indeterminate, but every stride it reads is static")
    result.evid(f"layout {run_data.layout}: {indeterminate} of {len(recs)} joined operands indeterminate")
    for rec in recs:
        result.evid(f"{rec['tag']}: {rec['outcome_type']} -> {rec['realized_verdict']}"
                    + (f" (coeff {rec['realized_coeff']})" if rec["realized_coeff"] is not None else ""))


def check_freeze(result: Result, run_data: artifacts.RunData, snapshot: dict | None = None) -> None:
    snap = run_data.snapshot if snapshot is None else snapshot
    manifest = run_data.manifest
    frozen = manifest.get("frozen_sha256")
    reads = {"prediction": manifest.get("prediction", {}).get("input_sha256_before")}
    for run, key in artifacts.RUN_KEYS.items():
        reads[run] = manifest.get("outcome", {}).get(f"{key}_input_sha256")
        inv_argv = manifest.get("outcome", {}).get(f"{key}_argv", [])
        if artifacts.FROZEN not in inv_argv[1:2]:
            result.fail(f"{run} run does not read {artifacts.FROZEN}: {inv_argv[1:2]}")
    result.evid(f"pre-bufferization pipeline {manifest.get('pre_bufferization', {}).get('pipeline')!r}")
    for who, sha in reads.items():
        if not frozen or sha != frozen:
            result.fail(f"{who} read sha256 {sha}; frozen.mlir is {frozen}")
    result.evid(f"prediction and both outcome runs read frozen.mlir, sha256 {frozen}")
    mods, errors = modules(run_data)
    if mods["frozen"] is None:
        result.fail(f"frozen.mlir unreadable: {errors}")
        return
    for snap_op in snap["ops"]:
        hits = join.ops_at(mods["frozen"], snap_op["loc"], snap_op["op_name"])
        if len(hits) != 1:
            result.fail(f"frozen.mlir has {len(hits)} {snap_op['op_name']} ops at {snap_op['loc']}")
            continue
        func, op = hits[0]
        raw = op.attr(join.TAG_ATTR)
        ir_op = join.read_op(func, op, ir.string_array(raw) if raw else [""] * len(op.operands))
        for snap_operand in snap_op["operands"]:
            ir_operand = ir_op.operands[snap_operand["operand_number"]]
            got = (ir_op.tags[ir_operand.index], ir_operand.role, list(ir_operand.shape or ()), ir_operand.indexing_map)
            want = (snap_operand["tag"], snap_operand["role"], snap_operand["shape"], snap_operand["indexing_map"])
            if got != want:
                result.fail(f"{snap_op['loc']} operand {snap_operand['operand_number']}: frozen.mlir {got}, snapshot {want}")
    snap_locs = {snap_op["loc"] for snap_op in snap["ops"]}
    for func in ir.functions(mods["frozen"]):
        for op in func.walk():
            if op.name.startswith("linalg.") and op.name not in (
                "linalg.yield", "linalg.index", "linalg.pack", "linalg.unpack"
            ) and op.loc not in snap_locs:
                result.fail(f"frozen.mlir {op.name} at {op.loc} is not in the snapshot")
    if not result.failures:
        result.evid(f"every linalg op in frozen.mlir is in the snapshot with the same operands and maps "
                    f"({len(snap['ops'])} op(s))")


def check_slices(result: Result, run_data: artifacts.RunData, sliced: list | None = None,
                 snapshot: dict | None = None, argv: tuple | None = None) -> None:
    mods, errors = modules(run_data)
    if sliced is None:
        if mods["frozen"] is None:
            result.fail(f"frozen.mlir unreadable: {errors}")
            return
        sliced = join.sliced_operands(mods["frozen"])
    snap = run_data.snapshot if snapshot is None else snapshot
    inv_argv = run_data.prediction_argv if argv is None else argv
    chain = (snap.get("follow_slice_chain") is True and snap.get("schema") == SCHEMA[True]
             and any(SLICE_CHAIN_OPTION in token for token in inv_argv))
    result.evid(f"operands fed by tensor.extract_slice: {sliced or 'none'}; "
                f"prediction ran {'with follow-slice-chain' if chain else 'map-only'}")
    if sliced and not chain:
        result.fail(f"map-only prediction on operands fed by tensor.extract_slice: {sliced}")


def check_realized_agreement(result: Result, run_data: artifacts.RunData,
                             records: list | None = None) -> None:
    recs = linkage_records(run_data) if records is None else records
    if not recs:
        result.fail("no joined operands to check against realized contiguity")
        return
    scored = 0
    informative = 0
    disagreements = 0
    model_errors = 0
    static_scored = 0
    for rec in recs:
        if rec["prediction_verdict"] in linkage.SCORED_VERDICTS:
            static_scored += 1
        if rec["resolution"] == "model-error":
            model_errors += 1
            result.fail(f"{rec['tag']}: resolution is model-error (predicted {rec['prediction_verdict']} "
                        f"{rec['prediction_coeff']}, realized {rec['realized_verdict']} {rec['realized_coeff']})")
        if rec["scoring_status"] != "scored":
            continue
        scored += 1
        if rec.get("layout_informative", True):
            informative += 1
        if rec["coeff_agrees"] is not True:
            disagreements += 1
            result.fail(f"{rec['tag']}: predicted coeff {rec['prediction_coeff']} != "
                        f"realized coeff {rec['realized_coeff']}")
        if rec["verdict_agrees"] is not True:
            disagreements += 1
            result.fail(f"{rec['tag']}: predicted verdict {rec['prediction_verdict']!r} != "
                        f"realized verdict {rec['realized_verdict']!r}")
    if run_data.layout == "identity" and static_scored > 0 and scored == 0:
        result.fail(f"identity layout had {static_scored} static scored operand(s) but 0 realized scored operands")
    result.evid(f"{scored} scored operand(s) ({informative} layout-informative), "
                f"{disagreements} disagreement(s), {model_errors} model-error(s)")


ATTRIB_STAT_FIELDS = (
    ("num_buffer_alloc", "num-buffer-alloc"),
    ("num_tensor_in_place", "num-tensor-in-place"),
    ("num_tensor_out_of_place", "num-tensor-out-of-place"),
)


def check_attrib(result: Result, run_data: artifacts.RunData,
                 attrib_records: tuple | list | None = None) -> None:
    meta = run_data.manifest.get("attrib") or {}
    if meta.get("exit_code") != 0:
        result.fail(f"attrib-opt exited {meta.get('exit_code')!r}")
        return
    lines = run_data.attrib_records if attrib_records is None else attrib_records
    if not lines or len(lines) < 2:
        result.fail("attrib/records.jsonl missing header or pass record")
        return
    header, rec = lines[0], lines[1]
    if header.get("schema") != "attrib.run/v1":
        result.fail(f"attrib header schema {header.get('schema')!r}, expected 'attrib.run/v1'")
    if header.get("probe") is not True:
        result.fail(f"attrib header probe={header.get('probe')!r}, expected True")
    want_opts = {"assumed_layout": "row-major-identity",
                 "follow_slice_chain": bool(meta.get("follow_slice_chain"))}
    if header.get("prediction_options") != want_opts:
        result.fail(f"attrib prediction_options {header.get('prediction_options')!r} != {want_opts!r}")
    if rec.get("status") != "ok":
        result.fail(f"attrib record status {rec.get('status')!r}, expected 'ok'")
        return
    probe = rec["before"]["probe_result"]
    if probe.get("status") != "ok":
        result.fail(f"attrib before.probe_result status {probe.get('status')!r}, expected 'ok'")
        return
    stock = _stats(run_data.outcome["full"]["stderr"])
    for probe_key, stock_key in ATTRIB_STAT_FIELDS:
        if probe.get(probe_key) != stock[stock_key]:
            result.fail(f"attrib probe {probe_key}={probe.get(probe_key)} != stock {stock_key}={stock[stock_key]}")
    if run_data.snapshot is None:
        result.fail("prediction snapshot missing; cannot compare attrib-opt ops")
        return
    snap_ops = {op["loc"]: op for op in run_data.snapshot.get("ops", [])}
    attrib_ops = {op["loc"]: op for op in rec["before"]["summary"].get("ops", [])}
    if set(attrib_ops) != set(snap_ops):
        result.fail(f"attrib ops {sorted(attrib_ops)} != prediction-opt ops {sorted(snap_ops)}")
    for loc in sorted(set(attrib_ops) & set(snap_ops)):
        got = [(o["operand"], o["verdict"], o["innermost_coeff"]) for o in attrib_ops[loc]["operands"]]
        want = [(o["operand_number"], o["verdict"], o["innermost_coeff"]) for o in snap_ops[loc]["operands"]]
        if got != want:
            result.fail(f"attrib {loc} operands {got} != prediction-opt {want}")
    if not result.failures:
        result.evid(f"attrib-opt probe stats match stock mlir-opt ({stock}); "
                    f"{len(attrib_ops)} op(s) match prediction-opt")


# Negative controls

def _first_operand(snap_or_exp: dict) -> dict:
    return snap_or_exp["ops"][0]["operands"][0]


def _control_pin(run_data):
    manifest = copy.deepcopy(run_data.manifest)
    manifest.setdefault("pin", {})["options_yaml"] = "0" * 40
    return dataclasses.replace(run_data, manifest=manifest), {}


def _control_expected(run_data):
    exp = copy.deepcopy(run_data.expected)
    operand = _first_operand(exp)
    operand["verdict"] = "contiguous" if operand["verdict"] != "contiguous" else "non-contiguous"
    return run_data, {"expected": exp}


def _control_separate(run_data):
    return run_data, {"argv": tuple(run_data.prediction_argv) + ("-one-shot-bufferize",)}


def _control_refusal(run_data):
    return run_data, {"probe": run_data.manifest.get("separation_probe_control")}


def _control_inputs(run_data):
    inv_argv = list(run_data.prediction_argv)
    inputs, _ = _argv_paths(inv_argv)
    inv_argv[inv_argv.index(inputs[0])] = artifacts.outcome_file("full", "mlir")
    return run_data, {"argv": tuple(inv_argv)}


def _control_sealed(run_data):
    return run_data, {"record": {"before": True, "after": True}}


def _control_read_only(run_data):
    echo = run_data.echo or b""
    marker = f"{{{join.TAG_ATTR} = ".encode()
    injected = echo.replace(marker, b'{prediction_verdict = "contiguous", ' + marker[1:], 1)
    return run_data, {"echo": injected if injected != echo else echo + b"\n"}


def _control_readouts(run_data):
    text = run_data.outcome["analysis-only"]["mlir"] or ""
    return run_data, {"texts": {"analysis_only": text.replace(join.INPLACE_ATTR, "__inplace_removed__")}}


def _control_options(run_data):
    run_opts = {run: (run_data.outcome[run]["opts"] or "").strip() for run in artifacts.RUN_KEYS}
    run_opts["analysis-only"] += " print-conflicts"
    return run_data, {"opts": run_opts}


def _control_agree(run_data):
    lines = (run_data.outcome["analysis-only"]["mlir"] or "").split("\n")
    for line_idx, line in enumerate(lines):
        if join.TAG_ATTR not in line or join.INPLACE_ATTR not in line:
            continue
        if f'{join.INPLACE_ATTR} = ["true"' in line:
            lines[line_idx] = line.replace(f'{join.INPLACE_ATTR} = ["true"', f'{join.INPLACE_ATTR} = ["false"', 1)
            break
        if f'{join.INPLACE_ATTR} = ["false"' in line:
            lines[line_idx] = line.replace(f'{join.INPLACE_ATTR} = ["false"', f'{join.INPLACE_ATTR} = ["true"', 1)
            break
    return run_data, {"texts": {"analysis_only": "\n".join(lines)}}


def _control_join(run_data):
    opds = (run_data.snapshot or {}).get("ops", [{}])[0].get("operands", [])
    if len(opds) >= 2:
        return run_data, {"swap": (opds[0]["operand_number"], opds[1]["operand_number"])}
    return run_data, {"swap": (0, 1)}


def _control_routing(run_data):
    recs = copy.deepcopy(linkage_records(run_data))
    for rec in recs:
        shaped = ir.parse_shaped(rec["outcome_type"] or "")
        affine_map = ir.parse_affine_map(rec["indexing_map"])
        if shaped is None or affine_map is None or rec["innermost_dim"] not in affine_map.results:
            continue
        dims = "".join(f"{'?' if dim is None else dim}x" for dim in shaped.shape)
        dyn_strides = ", ".join("?" for _ in shaped.shape)
        rec["outcome_type"] = f"memref<{dims}{shaped.element}, strided<[{dyn_strides}], offset: ?>>"
        rec["scoring_status"] = "scored"
        rec["realized_coeff"] = rec["prediction_coeff"]
        break
    return run_data, {"records": recs}


def _swap_results(indexing_map: str) -> str:
    head, _, results = indexing_map.partition(" -> ")
    parts = ir.split_top(results.strip()[1:-1])
    return f"{head} -> ({', '.join(reversed(parts))})"


def _control_freeze(run_data):
    snap = copy.deepcopy(run_data.snapshot)
    operand = _first_operand(snap)
    operand["indexing_map"] = _swap_results(operand["indexing_map"])
    return run_data, {"snapshot": snap}


def _control_slices(run_data):
    mods, _ = modules(run_data)
    found = join.sliced_operands(mods["frozen"]) if mods["frozen"] is not None else []
    snap = copy.deepcopy(run_data.snapshot)
    snap.pop("follow_slice_chain", None)
    snap["schema"] = SCHEMA[False]
    argv = tuple(token.replace(" " + SLICE_CHAIN_OPTION, "") for token in run_data.prediction_argv)
    return run_data, {"sliced": found or [(snap["ops"][0]["loc"], 0)], "snapshot": snap, "argv": argv}


def _control_realized_agreement(run_data):
    recs = copy.deepcopy(linkage_records(run_data))
    target = next((r for r in recs if r["scoring_status"] == "scored"), recs[0] if recs else None)
    if target is not None:
        target["scoring_status"] = "scored"
        target["coeff_agrees"] = False
        target["verdict_agrees"] = False
        target["realized_coeff"] = (target["prediction_coeff"] or 0) + 1
    return run_data, {"records": recs}


def _control_attrib(run_data):
    lines = copy.deepcopy(list(run_data.attrib_records or ()))
    if len(lines) >= 2:
        lines[1]["before"]["probe_result"]["num_buffer_alloc"] += 1
    return run_data, {"attrib_records": lines}


# (name, item, check, control, what the control breaks)
CHECKS = [
    ("pin_consistent", "pin", check_pin, _control_pin,
     "options.yaml records a different commit"),
    ("prediction_matches_expected", "expected", check_expected, _control_expected,
     "one expected verdict changed"),
    ("prediction_separate_invocation", "1", check_separate, _control_separate,
     "the snapshot invocation also asks for -one-shot-bufferize"),
    ("prediction_refuses_bufferization", "1", check_refusal, _control_refusal,
     "the same probe, recorded against stock mlir-opt"),
    ("prediction_inputs_disjoint_from_outcome", "1", check_inputs, _control_inputs,
     "the snapshot invocation reads outcome/full.mlir"),
    ("outcome_sealed_during_prediction_run", "1", check_sealed, _control_sealed,
     "outcome/ recorded as present while the prediction ran"),
    ("prediction_read_only", "1", check_read_only, _control_read_only,
     "a verdict attribute injected into echo.mlir"),
    ("outcome_readouts_present", "2", check_readouts, _control_readouts,
     f"{join.INPLACE_ATTR} removed from the analysis-only output"),
    ("outcome_options_differ_only_by_delta", "3", check_options, _control_options,
     "an extra option in the analysis-only run"),
    ("outcome_runs_agree", "3", check_agree, _control_agree,
     "the first in-place decision on the tagged op flipped to false"),
    ("join_consistent", "4", check_join, _control_join,
     "operands 0 and 1 mis-joined (swapped)"),
    ("dynamic_stride_routing", "5", check_routing, _control_routing,
     "one operand given a fully dynamic layout but left scored"),
    ("pipeline_freeze", "6", check_freeze, _control_freeze,
     "the snapshot's first operand map transposed, as if folded between the runs"),
    ("slice_operands_use_slice_chain", "7", check_slices, _control_slices,
     "a map-only prediction on an operand fed by tensor.extract_slice"),
    ("prediction_matches_realized", "8", check_realized_agreement, _control_realized_agreement,
     "a scored operand's realized coefficient perturbed to disagree with prediction"),
    ("attrib_opt_consistent", "9", check_attrib, _control_attrib,
     "attrib-opt probe num_buffer_alloc incremented by 1 relative to stock mlir-opt"),
]


def _run(name: str, item: str, check_fn, run_data, **kwargs) -> tuple[Result, BaseException | None]:
    result = Result(name, item)
    try:
        check_fn(result, run_data, **kwargs)
    except Exception as exc:  # a crash is a failure of the check, never a pass
        result.fail(f"check raised {type(exc).__name__}: {exc}")
        return result.complete(), exc
    return result.complete(), None


def run_all(run_data: artifacts.RunData) -> list[Result]:
    out = []
    for name, item, check_fn, control, what in CHECKS:
        out.append(_run(name, item, check_fn, run_data)[0])
        ctrl_result = Result(f"{name}.negative_control", item)
        ctrl_result.evid(f"violation: {what}")
        try:
            violated_data, kwargs = control(run_data)
            inner, raised = _run(name, item, check_fn, violated_data, **kwargs)
        except Exception as exc:
            inner, raised = None, exc
        if raised is not None:
            ctrl_result.fail(f"the check raised {type(raised).__name__}: {raised} instead of returning FAIL")
        elif inner.passed:
            ctrl_result.fail("the check passed on the violated evidence")
        else:
            more = f" (+{len(inner.failures) - 1} more)" if len(inner.failures) > 1 else ""
            ctrl_result.evid(f"the check failed as it should: {inner.failures[0]}{more}")
        out.append(ctrl_result.complete())
    return out
