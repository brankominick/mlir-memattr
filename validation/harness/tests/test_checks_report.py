"""Unit tests for validation.harness.{checks,artifacts,report,linkage} edge cases.

Run from the repo root:  python -m unittest discover -s validation/harness/tests -t .
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from .. import artifacts, checks, linkage, report


class LinkageEdgeCases(unittest.TestCase):
    def test_zero_d_linalg_realized_contiguity(self):
        res = linkage.realized_contiguity("memref<f32>", "() -> ()", 0)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.innermost_coeff, 0)
        self.assertEqual(res.verdict, "invariant")


class ChecksAndArtifacts(unittest.TestCase):
    def test_check_pin_pass_and_fail(self):
        rd = artifacts.RunData(
            name="r1", layout="identity", config={},
            manifest={"pin": {"options_yaml": "abc", "toolpaths": "abc"}},
            expected=None, snapshot=None, frozen=None, echo=None, roundtrip=None,
            prediction_argv=(), input_listing=(), input_hashes={}, outcome={},
        )
        res = checks.Result("pin", "pin")
        checks.check_pin(res, rd)
        self.assertTrue(res.complete().passed)

        rd_bad, kw = checks._control_pin(rd)
        res_bad = checks.Result("pin", "pin")
        checks.check_pin(res_bad, rd_bad, **kw)
        self.assertFalse(res_bad.complete().passed)

    def test_control_agree_flips_false_first_operand(self):
        rd = artifacts.RunData(
            name="r1", layout="identity", config={}, manifest={},
            expected=None, snapshot=None, frozen=None, echo=None, roundtrip=None,
            prediction_argv=(), input_listing=(), input_hashes={},
            outcome={
                "analysis-only": {
                    "mlir": 'linalg.generic {operand_tags = ["a"], __inplace_operands_attr__ = ["false", "true"]}',
                    "stderr": "", "opts": "",
                },
                "full": {"mlir": "", "stderr": "", "opts": ""},
            },
        )
        _, kw = checks._control_agree(rd)
        self.assertIn('__inplace_operands_attr__ = ["true", "true"]', kw["texts"]["analysis_only"])

    def test_artifacts_load_and_report_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dirs = []
            for layout, indet, scored in (("default", "indeterminate", "not-scored"),
                                          ("identity", "non-contiguous", "scored")):
                rdir = root / f"k-{layout}"
                rdir.mkdir()
                (rdir / artifacts.MANIFEST).write_text(json.dumps({
                    "layout": layout,
                    "kernel": {"name": "k.mlir"},
                    "pin": {"options_yaml": "abc", "toolpaths": "abc"},
                    "tools": {},
                }))
                (rdir / artifacts.CHECKS).write_text(json.dumps({
                    "passed": True,
                    "results": [
                        {"check": f"c_{item}", "item": item, "verdict": "PASS",
                         "evidence": [], "failures": []}
                        for item in checks.ITEMS
                    ],
                    "controls": [],
                }))
                (rdir / artifacts.LINKAGE).write_text(json.dumps({
                    "records": [{
                        "tag": "in_A",
                        "realized_verdict": indet,
                        "realized_coeff": None if indet == "indeterminate" else 64,
                        "outcome_type": "memref<64x96xf32>",
                        "scoring_status": scored,
                        "layout_informative": True,
                        "prediction_verdict": "non-contiguous",
                        "prediction_coeff": 64,
                        "analysis_only_root": {"kind": "argument"},
                        "full_root": {"kind": "argument"},
                        "resolution": "map-carried" if scored == "scored" else "indeterminate",
                        "coeff_agrees": True if scored == "scored" else None,
                        "verdict_agrees": True if scored == "scored" else None,
                    }]
                }))
                run_dirs.append(rdir)

            rd = artifacts.load(run_dirs[0], {})
            self.assertEqual(rd.layout, "default")

            summary = report.summarize(run_dirs, ["default", "identity"])
            for item, entry in summary["gate"].items():
                self.assertEqual(entry["verdict"], "PASS", f"gate item {item} failed: {entry}")

    def test_check_realized_agreement_and_attrib(self):
        good_rec = {
            "tag": "in_A", "scoring_status": "scored", "layout_informative": True,
            "prediction_verdict": "non-contiguous", "prediction_coeff": 64,
            "realized_verdict": "non-contiguous", "realized_coeff": 64,
            "coeff_agrees": True, "verdict_agrees": True, "resolution": "map-carried",
        }
        rd = artifacts.RunData(
            name="r1", layout="identity", config={},
            manifest={"attrib": {"exit_code": 0, "follow_slice_chain": False}},
            expected=None,
            snapshot={"ops": [{"loc": "loc(\"op\")", "operands": [
                {"operand_number": 0, "verdict": "non-contiguous", "innermost_coeff": 64},
            ]}]},
            frozen=None, echo=None, roundtrip=None,
            prediction_argv=(), input_listing=(), input_hashes={},
            outcome={
                "analysis-only": {"mlir": "", "stderr": "", "opts": ""},
                "full": {
                    "mlir": "",
                    "stderr": (
                        "===-------------------------------------------------------------------------===\n"
                        "                         ... Pass statistics report ...\n"
                        "===-------------------------------------------------------------------------===\n"
                        "  OneShotBufferizePass\n"
                        "    (S) 1 num-buffer-alloc        - Number of buffer allocations\n"
                        "    (S) 2 num-tensor-in-place     - Number of tensor operands bufferized in-place\n"
                        "    (S) 1 num-tensor-out-of-place - Number of tensor operands bufferized out-of-place\n"
                    ),
                    "opts": "",
                },
            },
            attrib_records=(
                {"schema": "attrib.run/v1", "probe": True,
                 "prediction_options": {"assumed_layout": "row-major-identity", "follow_slice_chain": False}},
                {"status": "ok", "before": {
                    "probe_result": {"status": "ok", "num_buffer_alloc": 1,
                                     "num_tensor_in_place": 2, "num_tensor_out_of_place": 1},
                    "summary": {"ops": [{"loc": "loc(\"op\")", "operands": [
                        {"operand": 0, "verdict": "non-contiguous", "innermost_coeff": 64},
                    ]}]},
                }},
            ),
        )
        # Item 8: pass, coeff disagreement, and model-error
        res_ok = checks.Result("prediction_matches_realized", "8")
        checks.check_realized_agreement(res_ok, rd, records=[good_rec])
        self.assertTrue(res_ok.complete().passed)

        bad_coeff = dict(good_rec, coeff_agrees=False, realized_coeff=16)
        res_bad = checks.Result("prediction_matches_realized", "8")
        checks.check_realized_agreement(res_bad, rd, records=[bad_coeff])
        self.assertFalse(res_bad.complete().passed)

        model_err = dict(good_rec, resolution="model-error")
        res_err = checks.Result("prediction_matches_realized", "8")
        checks.check_realized_agreement(res_err, rd, records=[model_err])
        self.assertFalse(res_err.complete().passed)

        # Item 9: attrib-opt pass and negative control fail
        res_a = checks.Result("attrib_opt_consistent", "9")
        checks.check_attrib(res_a, rd)
        self.assertTrue(res_a.complete().passed, res_a.failures)

        rd_bad, kw = checks._control_attrib(rd)
        res_a_bad = checks.Result("attrib_opt_consistent", "9")
        checks.check_attrib(res_a_bad, rd_bad, **kw)
        self.assertFalse(res_a_bad.complete().passed)


if __name__ == "__main__":
    unittest.main()
