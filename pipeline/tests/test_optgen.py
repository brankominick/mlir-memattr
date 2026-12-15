"""Tests for pipeline.optgen (option rendering, disjoint section validation, CLI).

Run from the repo root:  python -m unittest discover -s pipeline/tests -t .
"""

from __future__ import annotations

import contextlib
import io
import unittest
from unittest import mock

from pipeline import optgen


def config(common=None, layouts=None, delta=None) -> dict:
    """A small config with every section optgen reads."""
    return {
        "pipeline": {"pre_bufferization": "builtin.module(cse)"},
        "common": {"shared": True} if common is None else common,
        "layouts": {"empty": {}, "set": {"layout-opt": "v"}} if layouts is None else layouts,
        "analysis_only_delta": {"only-analysis": True} if delta is None else delta,
    }


class Rendering(unittest.TestCase):
    def test_order_is_common_then_preset_then_delta(self):
        cfg = config()
        self.assertEqual(optgen.options(cfg, "set", "full"), "shared layout-opt=v")
        self.assertEqual(optgen.options(cfg, "set", "analysis-only"),
                         "shared layout-opt=v only-analysis")

    def test_value_spelling(self):
        cfg = config(common={}, layouts={"p": {"t": True, "f": False, "n": 3, "s": "x"}})
        self.assertEqual(optgen.options(cfg, "p", "full"), "t f=false n=3 s=x")

    def test_unrenderable_values_raise(self):
        for value in (None, 1.5, [1], {"k": 1}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    optgen.options(config(layouts={"p": {"k": value}}), "p", "full")

    def test_pass_spec_is_the_full_run(self):
        cfg = config()
        self.assertEqual(optgen.pass_spec(cfg, "set"), "one-shot-bufferize{shared layout-opt=v}")

    def test_pass_spec_per_run(self):
        cfg = config()
        self.assertEqual(optgen.pass_spec(cfg, "set", "full"), optgen.pass_spec(cfg, "set"))
        self.assertEqual(optgen.pass_spec(cfg, "set", "analysis-only"),
                         "one-shot-bufferize{shared layout-opt=v only-analysis}")
        with self.assertRaises(ValueError):
            optgen.pass_spec(cfg, "set", "base")

    def test_layouts_in_file_order(self):
        self.assertEqual(optgen.layouts(config()), ["empty", "set"])

    def test_delta_tokens(self):
        self.assertEqual(optgen.delta_tokens(config()), ["only-analysis"])

    def test_pre_bufferization(self):
        self.assertEqual(optgen.pre_bufferization(config()), "builtin.module(cse)")


class Validation(unittest.TestCase):
    def test_overlapping_sections_raise_for_both_runs(self):
        cases = {
            "common and preset": config(common={"k": True}, layouts={"p": {"k": "v"}}),
            "preset and delta": config(layouts={"p": {"k": True}}, delta={"k": True}),
            "common and delta": config(common={"k": True}, layouts={"p": {}}, delta={"k": True}),
        }
        for name, cfg in cases.items():
            for run in optgen.RUNS:
                with self.subTest(overlap=name, run=run):
                    with self.assertRaisesRegex(ValueError, "is in both"):
                        optgen.options(cfg, "p", run)

    def test_null_preset_raises(self):
        with self.assertRaises(TypeError):
            optgen.options(config(layouts={"p": None}), "p", "full")

    def test_unknown_layout_raises(self):
        with self.assertRaises(KeyError):
            optgen.options(config(), "missing", "full")

    def test_runs_are_the_two_outcomes(self):
        self.assertEqual(optgen.RUNS, ("analysis-only", "full"))
        with self.assertRaises(ValueError):
            optgen.options(config(), "empty", "base")


class ShippedConfig(unittest.TestCase):
    def setUp(self):
        self.cfg = optgen.load()

    def test_default_preset_is_an_empty_mapping(self):
        self.assertEqual(self.cfg["layouts"]["default"], {})

    def test_pin_commit_is_a_full_sha(self):
        self.assertRegex(optgen.pin_commit(self.cfg), r"^[0-9a-f]{40}$")

    def test_analysis_only_adds_exactly_the_delta(self):
        # options.yaml: the delta is the only permitted difference between the runs.
        delta = optgen.delta_tokens(self.cfg)
        self.assertTrue(delta)
        for layout in self.cfg["layouts"]:
            with self.subTest(layout=layout):
                full = optgen.options(self.cfg, layout, "full").split()
                analysis = optgen.options(self.cfg, layout, "analysis-only").split()
                self.assertEqual(analysis, full + delta)


class CommandLine(unittest.TestCase):
    def run_main(self, *args: str) -> str:
        out = io.StringIO()
        with mock.patch("sys.argv", ["optgen", *args]), contextlib.redirect_stdout(out):
            self.assertEqual(optgen.main(), 0)
        return out.getvalue()

    def test_prints_the_options_string(self):
        printed = self.run_main("--layout", "identity", "--run", "analysis-only")
        self.assertEqual(printed, optgen.options(optgen.load(), "identity", "analysis-only") + "\n")

    def test_rejects_run_base(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            self.run_main("--layout", "default", "--run", "base")
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
