// Transposed-LHS kernel - exactly one operand flips relative to
// contiguity-matmul.mlir. SODA-OPT baseline does not move.
//
// RUN: prediction-opt %s -contiguity-snapshot="snapshot-file=%t.json" -o /dev/null
// RUN: FileCheck --input-file=%t.json %s

func.func @transposed(%At: tensor<128x64xf32>, %B: tensor<128x96xf32>,
                      %C: tensor<64x96xf32>) -> tensor<64x96xf32> {
  %0 = linalg.matmul
      indexing_maps = [affine_map<(m, n, k) -> (k, m)>,
                       affine_map<(m, n, k) -> (k, n)>,
                       affine_map<(m, n, k) -> (m, n)>]
      ins(%At, %B : tensor<128x64xf32>, tensor<128x96xf32>)
      outs(%C : tensor<64x96xf32>) -> tensor<64x96xf32>
  return %0 : tensor<64x96xf32>
}

// LHS (k, m) over 128x64 -> 1*d0 + 64*d2 : coeff(d2) = 64. The flip.
// Compare contiguity-matmul.mlir, where the same operand slot reads coeff 1.
// CHECK:      "indexing_map": "(d0, d1, d2) -> (d2, d0)"
// CHECK-NEXT: "innermost_coeff": 64
// CHECK:      "offset_expr": "1*d0 + 64*d2"
// CHECK:      "verdict": "non-contiguous"

// Metric 3: identical to the plain kernel's. The baseline is blind to the flip
// by construction, because it has no memory term at all.
// CHECK: "intensity": 1572864