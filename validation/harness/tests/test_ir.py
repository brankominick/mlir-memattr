"""Tests for the generic-form IR reader.

Run from the repo root:  python -m unittest discover -s validation/harness/tests -t .
"""

from __future__ import annotations

from pathlib import Path
import unittest

from .. import ir

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


class Parsing(unittest.TestCase):
    def test_reads_every_capture(self):
        for name in ("out-of-place.frozen.mlir", "out-of-place.analysis-only.mlir", "out-of-place.full.mlir"):
            with self.subTest(name=name):
                top = ir.parse(fixture(name))
                self.assertEqual(top.name, "builtin.module")
                self.assertEqual([func.name for func in ir.functions(top)], ["func.func"])

    def test_tagged_op(self):
        (func, op, tags), = ir.tagged_ops(ir.parse(fixture("out-of-place.full.mlir")), "operand_tags")
        self.assertEqual(op.name, "linalg.generic")
        self.assertEqual(tags, ["in_A_4x8", "out_C_8x4"])
        self.assertEqual(op.loc, 'loc("fixture.transpose")')
        self.assertEqual(op.operand_types, ["memref<4x8xf32>", "memref<8x4xf32>"])
        self.assertEqual(ir.i32_array(op.prop("operandSegmentSizes")), [1, 1])
        self.assertEqual(ir.affine_maps(op.prop("indexing_maps")),
                         ["(d0, d1) -> (d0, d1)", "(d0, d1) -> (d1, d0)"])

    def test_entry_block_arguments_keep_their_locations(self):
        func = ir.functions(ir.parse(fixture("out-of-place.frozen.mlir")))[0]
        args = func.regions[0][0].args
        self.assertEqual([(arg.name, arg.type, arg.loc) for arg in args],
                         [("%arg0", "tensor<4x8xf32>", 'loc("arg_A_4x8")'),
                          ("%arg1", "tensor<8x4xf32>", 'loc("arg_C_8x4")')])

    def test_values_resolve_within_the_function(self):
        func = ir.functions(ir.parse(fixture("out-of-place.full.mlir")))[0]
        table = ir.values(func)
        (op,) = [node for node in func.walk() if node.name == "linalg.generic"]
        self.assertIsInstance(table[op.operands[0]], ir.BlockArg)
        self.assertEqual(table[op.operands[1]].name, "memref.alloc")

    def test_malformed_text_raises(self):
        good = fixture("out-of-place.frozen.mlir")
        cases = {
            "truncated": good[: len(good) // 2],
            "trailing text": good + "junk",
            "operand without a type": good.replace("(tensor<4x8xf32>, tensor<8x4xf32>) -> tensor<8x4xf32>",
                                                   "(tensor<4x8xf32>) -> tensor<8x4xf32>", 1),
        }
        for name, text in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ir.IRError):
                    ir.parse(text)


class Decoding(unittest.TestCase):
    def test_split_top_ignores_nested_commas_arrows_and_strings(self):
        text = 'a = [1, 2], b = affine_map<(d0, d1) -> (d1, d0)>, c = "x, y>", d'
        self.assertEqual(ir.split_top(text),
                         ["a = [1, 2]", "b = affine_map<(d0, d1) -> (d1, d0)>", 'c = "x, y>"', "d"])

    def test_dict_and_strings(self):
        parsed = ir.parse_dict('{k = ["a\\22b", "c"], unit, "quoted key" = 1}')
        self.assertEqual(ir.string_array(parsed["k"]), ['a"b', "c"])
        self.assertEqual(parsed["unit"], "")
        self.assertEqual(parsed["quoted key"], "1")
        with self.assertRaises(ir.IRError):
            ir.parse_dict("{k = 1, k = 2}")

    def test_shaped_types(self):
        cases = {
            "tensor<64x128xf32>": ("tensor", (64, 128), (128, 1), 0),
            "memref<64x96xf32>": ("memref", (64, 96), (96, 1), 0),
            "memref<128x16xf32, strided<[64, 1], offset: ?>>": ("memref", (128, 16), (64, 1), None),
            "memref<4x8xf32, strided<[?, ?], offset: ?>>": ("memref", (4, 8), (None, None), None),
            "memref<4xf32, strided<[2]>>": ("memref", (4,), (2,), 0),
            "memref<?x8xf32>": ("memref", (None, 8), (8, 1), 0),
            "memref<4x?xf32>": ("memref", (4, None), (None, 1), 0),
        }
        for text, (kind, shape, strides, offset) in cases.items():
            with self.subTest(type=text):
                shaped = ir.parse_shaped(text)
                self.assertEqual((shaped.kind, shaped.shape, shaped.strides, shaped.offset),
                                 (kind, shape, strides, offset))
        self.assertIsNone(ir.parse_shaped("f32"))
        self.assertIsNone(ir.parse_shaped("memref<4x4xf32, affine_map<(d0, d1) -> (d1, d0)>>").strides)
        # Unknown #... layout attribute must not be silently treated as identity.
        self.assertIsNone(ir.parse_shaped("memref<4x4xf32, #custom.tiled_layout<4>>").strides)
        # Explicit memory-space attributes still have identity strides.
        self.assertEqual(ir.parse_shaped("memref<4x8xf32, #gpu.address_space<workgroup>>").strides, (8, 1))
        self.assertEqual(ir.parse_shaped("memref<4x8xf32, 1>").strides, (8, 1))
        # Unranked shaped types must not be silently misparsed as 0-D identity-strided.
        with self.assertRaises(ir.IRError):
            ir.parse_shaped("tensor<*xf32>")
        with self.assertRaises(ir.IRError):
            ir.parse_shaped("memref<*xf32>")

    def test_affine_maps(self):
        self.assertEqual(ir.parse_affine_map("(d0, d1, d2) -> (d2, d0)"), ir.AffineMap(3, (2, 0)))
        self.assertEqual(ir.parse_affine_map("(d0) -> (0, d0)"), ir.AffineMap(1, (("const", 0), 0)))
        self.assertIsNone(ir.parse_affine_map("(d0, d1) -> (d0 + d1)"))
        with self.assertRaises(ir.IRError):
            ir.parse_affine_map("(d0)[s0] -> (d0 + s0)")


if __name__ == "__main__":
    unittest.main()
