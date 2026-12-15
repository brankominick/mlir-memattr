// Verify verdict with check on decision rule on the plain matmul at the level of the
// composed offset  
// RUN: prediction-opt %s -contiguity-snapshot="snapshot-file=%t.json" -o /dev/null
// RUN: FileCheck --input-file=%t.json %s

func.func @plain(%A: tensor<64x128xf32>, %B: tensor<128x96xf32>,
                 %C: tensor<64x96xf32>) -> tensor<64x96xf32> {
    %0 = linalg.matmul
        indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                        affine_map<(m, n, k) -> (k, n)>,
                        affine_map<(m, n, k) -> (m, n)>]
        ins(%A, %B : tensor<64x128xf32>, tensor<128x96xf32>)
        outs(%C : tensor<64x96xf32>) -> tensor<64x96xf32>
    return %0 : tensor<64x96xf32>
}

// coefficient of d2 in the composed offset.
// CHECK: "innermost_dim": 2
// CHECK: "innermost_is_reduction": true

// LHS (m, k) over 64x128 -> 128*d0 + 1*d2 : coeff(d2) = 1
// CHECK:      "indexing_map": "(d0, d1, d2) -> (d0, d2)"
// CHECK-NEXT: "innermost_coeff": 1
// CHECK:      "offset_expr": "128*d0 + 1*d2"
// CHECK:      "verdict": "contiguous"

// RHS (k, n) over 128x96 -> 1*d1 + 96*d2 : coeff(d2) = 96.
// plain matmul is NOT all-contiguous. Its RHS is strided by
// N in the reduction loop, which is why BLAS packs B
// CHECK:      "indexing_map": "(d0, d1, d2) -> (d2, d1)"
// CHECK-NEXT: "innermost_coeff": 96
// CHECK:      "offset_expr": "1*d1 + 96*d2"
// CHECK:      "verdict": "non-contiguous"

// OUT (m, n) over 64x96 -> d2 absent : coeff(d2) = 0, reuse not streaming
// CHECK:      "indexing_map": "(d0, d1, d2) -> (d0, d1)"
// CHECK-NEXT: "innermost_coeff": 0
// CHECK:      "verdict": "invariant"

// SODA-OPT baseline: 2 * 64 * 96 * 128 = 1572864, ops only
// CHECK:      "counted_ops": [
// CHECK-NEXT:   "arith.mulf"
// CHECK-NEXT:   "arith.addf"
// CHECK:      "innermost_arith_ops": 2
// CHECK:      "intensity": 1572864
// CHECK:      "memory_term": null