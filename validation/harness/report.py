"""Batch validation report writer (<timestamp>-report.json and .md).

Summarizes MANIFEST.json, checks.json, and linkage.json across all runs in a batch and
verifies batch-level layout coverage and indeterminate routing.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import artifacts
from .checks import ITEMS, Result


def _load(run_dir: Path) -> dict:
    return {
        filename: json.loads((run_dir / filename).read_text())
        for filename in (artifacts.MANIFEST, artifacts.CHECKS, artifacts.LINKAGE)
    }


def _batch_checks(runs: dict, layouts: list[str]) -> list[Result]:
    cov = Result("layouts_covered", "5")
    seen = sorted({run_data[artifacts.MANIFEST]["layout"] for run_data in runs.values()})
    cov.evid(f"layouts run: {seen}; requested: {list(layouts)}")
    for layout in layouts:
        if layout not in seen:
            cov.fail(f"no run under layout {layout}")

    demo = Result("indeterminate_routing_demonstrated", "5")
    total_joined = 0
    indeterminate_tags = []
    scored_tags = []
    for run_name, run_data in runs.items():
        for rec in run_data[artifacts.LINKAGE]["records"]:
            total_joined += 1
            label = f"{run_name}: {rec['tag']}"
            if rec["realized_verdict"] == "indeterminate":
                indeterminate_tags.append(label)
            if rec["scoring_status"] == "scored":
                scored_tags.append(label)
    demo.evid(
        f"{len(indeterminate_tags)} operand(s) routed to indeterminate, "
        f"{len(scored_tags)} scored, of {total_joined} joined"
    )
    if not indeterminate_tags:
        demo.fail("no operand in this batch was routed to indeterminate")
    if not scored_tags:
        demo.fail("no operand in this batch was scored")
    return [cov.complete(), demo.complete()]


def summarize(run_dirs: list[Path], layouts: list[str]) -> dict:
    runs = {run_dir.name: _load(run_dir) for run_dir in run_dirs}
    gate = {}
    for item, label in ITEMS.items():
        names = set()
        failed = set()
        found_any = False
        for run_name, run_data in runs.items():
            for res in run_data[artifacts.CHECKS]["results"]:
                if res["item"] != item:
                    continue
                found_any = True
                names.add(res["check"])
                if res["verdict"] != "PASS":
                    failed.add(f"{run_name}: {res['check']}")
        gate[item] = {
            "label": label,
            "verdict": "PASS" if found_any and not failed else "FAIL",
            "checks": sorted(names),
            "failed": sorted(failed),
        }

    batch = _batch_checks(runs, layouts)
    for res in batch:
        if res.passed is False:
            gate[res.item]["verdict"] = "FAIL"
            gate[res.item]["failed"].append(f"batch: {res.name}")
        gate[res.item]["checks"].append(f"batch: {res.name}")

    fraction = {}
    for layout in layouts:
        indeterminate_count = 0
        joined_count = 0
        for run_data in runs.values():
            if run_data[artifacts.MANIFEST]["layout"] != layout:
                continue
            for rec in run_data[artifacts.LINKAGE]["records"]:
                joined_count += 1
                if rec["realized_verdict"] == "indeterminate":
                    indeterminate_count += 1
        fraction[layout] = {"indeterminate": indeterminate_count, "joined": joined_count}

    operands = []
    for name, run_data in runs.items():
        for rec in run_data[artifacts.LINKAGE]["records"]:
            operands.append({
                "run": name,
                "kernel": run_data[artifacts.MANIFEST]["kernel"]["name"],
                "layout": run_data[artifacts.MANIFEST]["layout"],
                "tag": rec["tag"],
                "prediction_verdict": rec["prediction_verdict"],
                "prediction_coeff": rec["prediction_coeff"],
                "outcome_type": rec["outcome_type"],
                "realized_verdict": rec["realized_verdict"],
                "realized_coeff": rec["realized_coeff"],
                "layout_informative": rec.get("layout_informative", True),
                "coeff_agrees": rec["coeff_agrees"],
                "verdict_agrees": rec["verdict_agrees"],
                "analysis_only_buffer": (rec["analysis_only_root"] or {}).get("kind"),
                "full_buffer": (rec["full_root"] or {}).get("kind"),
                "resolution": rec["resolution"],
            })

    run_checks = {}
    for run_name, run_data in runs.items():
        check_results = run_data[artifacts.CHECKS]["results"]
        run_checks[run_name] = {
            "passed": run_data[artifacts.CHECKS]["passed"],
            "results": len(check_results),
            "failed": [res["check"] for res in check_results if res["verdict"] != "PASS"],
        }

    return {
        "schema": "validation.report/v1",
        "runs": list(runs),
        "passed": all(gate_entry["verdict"] == "PASS" for gate_entry in gate.values()),
        "gate": gate,
        "batch_checks": [res.to_json() for res in batch],
        "run_checks": run_checks,
        "indeterminate_fraction": fraction,
        "operands": operands,
    }


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def markdown(rep: dict) -> str:
    checks_per_run = next(iter(rep["run_checks"].values()))["results"] if rep["run_checks"] else 0
    gate_verdict = "PASS" if rep["passed"] else "FAIL"
    out = [
        f"# Instrument validation report {rep['timestamp_utc']}",
        "",
        f"Gate: **{gate_verdict}**. Runs: {len(rep['runs'])}, "
        f"each with {checks_per_run} check and negative-control results.",
        "",
        "| Item | What | Verdict | Checks | Failed |",
        "|---|---|---|---|---|",
    ]
    for item, gate_entry in rep["gate"].items():
        failed_str = ", ".join(gate_entry["failed"]) or "-"
        out.append(
            f"| {item} | {gate_entry['label']} | {gate_entry['verdict']} "
            f"| {len(gate_entry['checks'])} | {failed_str} |"
        )
    out += ["", "| Run | Passed | Failed checks |", "|---|---|---|"]
    for name, run_check in rep["run_checks"].items():
        passed_str = "yes" if run_check["passed"] else "no"
        failed_str = ", ".join(run_check["failed"]) or "-"
        out.append(f"| {name} | {passed_str} | {failed_str} |")
    out += ["", "| Layout | Indeterminate | Joined operands |", "|---|---|---|"]
    for layout, counts in rep["indeterminate_fraction"].items():
        out.append(f"| {layout} | {counts['indeterminate']} | {counts['joined']} |")
    out += ["", "| Kernel | Layout | Operand | Prediction (coeff) | Outcome type | Realized (coeff) | "
            "Layout informative | Coeff agrees | Buffer: analysis-only / full | Resolution |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for operand in rep["operands"]:
        out.append(
            f"| {operand['kernel']} | {operand['layout']} | {operand['tag']} "
            f"| {operand['prediction_verdict']} ({operand['prediction_coeff']}) "
            f"| `{operand['outcome_type']}` | {operand['realized_verdict']} ({_cell(operand['realized_coeff'])}) "
            f"| {_cell(operand.get('layout_informative', True))} | {_cell(operand['coeff_agrees'])} "
            f"| {operand['analysis_only_buffer']} / {operand['full_buffer']} | {_cell(operand['resolution'])} |"
        )
    return "\n".join(out) + "\n"


def write(results_dir: Path, timestamp: str, run_dirs: list[Path], layouts: list[str]) -> dict:
    rep = summarize(run_dirs, layouts)
    rep = {"schema": rep.pop("schema"), "timestamp_utc": timestamp, **rep}
    stem = f"{timestamp}-report"
    with open(results_dir / f"{stem}.json", "x") as file_handle:
        file_handle.write(json.dumps(rep, indent=2) + "\n")
    with open(results_dir / f"{stem}.md", "x") as file_handle:
        file_handle.write(markdown(rep))
    return {"file": stem, "passed": rep["passed"]}
