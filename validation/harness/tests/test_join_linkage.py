"""Tests for the operand join, buffer roots and linkage records

Run from the repo root:  python -m unittest discover -s validation/harness/tests -t .
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import unittest

from .. import ir, join, linkage

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def load():
    snapshot = json.loads((FIXTURES / "out-of-place.snapshot.json").read_text())
    modules = {key: ir.parse((FIXTURES / f"out-of-place.{name}.mlir").read_text())
               for key, name in (("frozen", "frozen"), ("analysis_only", "analysis-only"), ("full", "full"))}
    return snapshot, modules


class Join(unittest.TestCase):
    def setUp(self):
        self.snapshot, self.modules = load()
        self.pairs, self.problems = join.tag_join(self.snapshot, self.modules)

    def test_every_operand_joins_in_every_module(self):
        self.assertEqual(self.problems, [])
        self.assertEqual([pair.tag for pair in self.pairs], ["in_A_4x8", "out_C_8x4"])
        for pair in self.pairs:
            self.assertEqual(join.pair_problems(pair, self.snapshot), [])
            for name, (_ir_op, operand_idx) in pair.targets.items():
                self.assertEqual(operand_idx, pair.operand_number, name)

    def test_a_mis_join_is_reported(self):
        input_pair, output_pair = self.pairs

        def swap_operand(pair, operand_idx):
            return dataclasses.replace(
                pair,
                targets={mod_name: (target[0], operand_idx) for mod_name, target in pair.targets.items()},
            )

        problems = (
            join.pair_problems(swap_operand(input_pair, 1), self.snapshot)
            + join.pair_problems(swap_operand(output_pair, 0), self.snapshot)
        )
        self.assertTrue(any("shape" in msg for msg in problems), problems)
        self.assertTrue(any("role" in msg for msg in problems), problems)

    def test_missing_op_is_a_problem_not_a_skip(self):
        modules = dict(self.modules, full=None)
        _, problems = join.tag_join(self.snapshot, modules)
        self.assertEqual(problems, ["full: 0 ops carry operand_tags = ['in_A_4x8', 'out_C_8x4'] (want 1)"])

    def test_structural_witness_agrees(self):
        for name, module in self.modules.items():
            self.assertEqual(join.structural_mapping(self.snapshot["ops"][0], module), {0: 0, 1: 1}, name)

    def test_inserted_ops_share_the_location(self):
        # Structural matching looks up ops by both location and name.
        loc = self.snapshot["ops"][0]["loc"]
        names = sorted(
            op.name for func in ir.functions(self.modules["full"]) for op in func.walk() if op.loc == loc
        )
        self.assertEqual(names, ["linalg.generic", "memref.alloc", "memref.copy"])

    def test_buffer_roots(self):
        input_pair, output_pair = self.pairs
        roots = {
            pair.tag: (
                join.analysis_only_root(*self.target(pair, "analysis_only")),
                join.full_root(*self.target(pair, "full")),
            )
            for pair in (input_pair, output_pair)
        }
        analysis_only, full = roots["in_A_4x8"]
        self.assertEqual((analysis_only.kind, analysis_only.detail, full.kind, full.detail),
                         ("argument", "0", "argument", "0"))
        analysis_only, full = roots["out_C_8x4"]
        self.assertEqual((analysis_only.kind, full.kind, full.detail), ("new-buffer", "new-buffer", "memref.alloc"))
        self.assertEqual(analysis_only.key(), full.key())

    def target(self, pair, name):
        ir_op, operand_idx = pair.targets[name]
        return ir_op.func, ir_op.op, operand_idx

    def test_no_sliced_operands_in_fixture(self):
        self.assertEqual(join.sliced_operands(self.modules["frozen"]), [])


class Linkage(unittest.TestCase):
    def setUp(self):
        self.snapshot, modules = load()
        pairs, _ = join.tag_join(self.snapshot, modules)
        self.recs = {rec["tag"]: rec for rec in linkage.records(self.snapshot, pairs)}

    def test_contiguous_operand_is_scored(self):
        rec = self.recs["in_A_4x8"]
        self.assertEqual((rec["realized_verdict"], rec["realized_coeff"], rec["coeff_agrees"], rec["resolution"]),
                         ("contiguous", 1, True, None))

    def test_out_of_place_operand_resolves_as_inserted_copy(self):
        rec = self.recs["out_C_8x4"]
        self.assertEqual((rec["prediction_verdict"], rec["prediction_coeff"]), ("non-contiguous", 4))
        self.assertEqual((rec["realized_coeff"], rec["coeff_agrees"]), (4, True))
        self.assertEqual(rec["resolution"], "inserted-copy")

    def test_dynamic_stride_routing(self):
        cases = [
            # (type, map, innermost) -> (verdict, innermost coeff)
            (("memref<128x16xf32, strided<[64, 1], offset: ?>>", "(d0, d1, d2) -> (d2, d0)", 2), ("non-contiguous", 64)),
            (("memref<128x16xf32, strided<[?, ?], offset: ?>>", "(d0, d1, d2) -> (d2, d0)", 2), ("indeterminate", None)),
            (("memref<64x96xf32, strided<[?, ?], offset: ?>>", "(d0, d1, d2) -> (d0, d1)", 2), ("invariant", 0)),
            (("memref<64x96xf32, strided<[?, 1], offset: ?>>", "(d0, d1) -> (d0, d1)", 1), ("contiguous", 1)),
            (("memref<64x96xf32, affine_map<(d0, d1) -> (d1, d0)>>", "(d0, d1) -> (d0, d1)", 1), ("unsupported-layout", None)),
        ]
        for (type_text, map_text, inner), (verdict, coeff) in cases:
            with self.subTest(type=type_text, map=map_text):
                realized = linkage.realized_contiguity(type_text, map_text, inner)
                self.assertEqual((realized.verdict, realized.innermost_coeff), (verdict, coeff))
                self.assertEqual(linkage.depends_on_dynamic_stride(type_text, map_text, inner), coeff is None)

    def test_resolution_order(self):
        base = {"analysis_only_root": {"kind": "argument"}, "full_root": {"kind": "argument"}, "realized_coeff": 64}
        self.assertEqual(linkage.resolution(base, folded=True), "folded-away")
        self.assertEqual(linkage.resolution(base, folded=False), "map-carried")
        self.assertEqual(linkage.resolution(dict(base, realized_coeff=None), folded=False), "indeterminate")
        self.assertEqual(linkage.resolution(dict(base, realized_coeff=1), folded=False), "model-error")
        self.assertEqual(linkage.resolution(dict(base, realized_coeff=0), folded=False), "model-error")
        new = {"kind": "new-buffer"}
        self.assertEqual(linkage.resolution(dict(base, realized_coeff=None, analysis_only_root=new, full_root=new),
                                            folded=False), "inserted-copy")

    def test_dynamic_layout_invariant_is_not_layout_informative(self):
        # Per-term math scores 0 * ? = 0 as invariant, but marks layout_informative=False.
        snap = {
            "ops": [{
                "loc": 'loc("k":1:1)',
                "innermost_dim": 2,
                "operands": [{
                    "operand_number": 0, "tag": "out_C", "role": "out", "indexing_map": "(d0, d1, d2) -> (d0, d1)",
                    "verdict": "invariant", "innermost_coeff": 0, "assumed_strides": [96, 1],
                    "iteration_coeffs": [96, 1, 0],
                }],
            }]
        }
        mod = ir.parse(
            '"builtin.module"() ({\n'
            '  "func.func"() <{function_type = (memref<64x96xf32, strided<[?, ?], offset: ?>>) -> (), '
            'sym_name = "f"}> ({\n'
            '  ^bb0(%arg0: memref<64x96xf32, strided<[?, ?], offset: ?>> loc("arg0")):\n'
            '    "linalg.generic"(%arg0) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1)>], '
            'iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, '
            '#linalg.iterator_type<reduction>], operandSegmentSizes = array<i32: 0, 1>}> ({\n'
            '    ^bb0(%a: f32 loc("k":1:1)):\n'
            '      "linalg.yield"(%a) : (f32) -> () loc("k":1:1)\n'
            '    }) {operand_tags = ["out_C"]} : '
            '(memref<64x96xf32, strided<[?, ?], offset: ?>>) -> () loc("k":1:1)\n'
            '    "func.return"() : () -> () loc("k":2:1)\n'
            '  }) : () -> () loc("k":0:1)\n'
            '}) : () -> () loc("k":0:0)\n'
        )
        pairs, problems = join.tag_join(snap, {"full": mod})
        self.assertEqual(problems, [])
        recs = linkage.records(snap, pairs)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["realized_verdict"], "invariant")
        self.assertEqual(recs[0]["realized_coeff"], 0)
        self.assertFalse(recs[0]["layout_informative"])


if __name__ == "__main__":
    unittest.main()
