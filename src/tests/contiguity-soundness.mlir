// Soundness regressions for ContiguityAnalysis slice-chain tracking (Patch 2.3):
//   1. K-tiled matmul carrying an accumulator slice via scf.for iter_args + DPS yield
//   2. In-place DPS chain over a slice (extract_slice -> linalg.add -> linalg.transpose)
//   3. Non-loop tensor.insert_slice preserving parent slice strides
//   4. scf.if yielding mismatched layouts fails closed; matching slice layouts preserve stride
//   5. tensor.expand_shape over a sliced loop iter_arg fails closed (unsupported-slice-chain)
//
// RUN: prediction-opt %s -contiguity-snapshot="snapshot-file=%t.json follow-slice-chain=true" -o /dev/null
// RUN: FileCheck --input-file=%t.json %s

// 1. K-tiled matmul: accumulator slice carried through scf.for iter_args updated by linalg.matmul.
func.func @k_tiled_matmul(%At: tensor<128x64xf32>, %B: tensor<128x96xf32>,
                          %C: tensor<64x96xf32>) -> tensor<64x96xf32> {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c24 = arith.constant 24 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c96 = arith.constant 96 : index
  %c128 = arith.constant 128 : index
  %res = scf.for %m = %c0 to %c64 step %c16 iter_args(%accM = %C) -> (tensor<64x96xf32>) {
    %innerN = scf.for %n = %c0 to %c96 step %c24 iter_args(%accN = %accM) -> (tensor<64x96xf32>) {
      %outTile = tensor.extract_slice %accN[%m, %n] [16, 24] [1, 1]
          : tensor<64x96xf32> to tensor<16x24xf32>
      %accTile = scf.for %k = %c0 to %c128 step %c32 iter_args(%accK = %outTile) -> (tensor<16x24xf32>) {
        %lhsT = tensor.extract_slice %At[%k, %m] [32, 16] [1, 1]
            : tensor<128x64xf32> to tensor<32x16xf32>
        %rhs  = tensor.extract_slice %B[%k, %n] [32, 24] [1, 1]
            : tensor<128x96xf32> to tensor<32x24xf32>
        %mm = linalg.matmul
            indexing_maps = [affine_map<(m, n, k) -> (k, m)>,
                             affine_map<(m, n, k) -> (k, n)>,
                             affine_map<(m, n, k) -> (m, n)>]
            ins(%lhsT, %rhs : tensor<32x16xf32>, tensor<32x24xf32>)
            outs(%accK : tensor<16x24xf32>) -> tensor<16x24xf32> loc("k_tiled.mm")
        scf.yield %mm : tensor<16x24xf32>
      }
      %upd = tensor.insert_slice %accTile into %accN[%m, %n] [16, 24] [1, 1]
          : tensor<16x24xf32> into tensor<64x96xf32>
      scf.yield %upd : tensor<64x96xf32>
    }
    scf.yield %innerN : tensor<64x96xf32>
  }
  return %res : tensor<64x96xf32>
}

// 2. In-place DPS chain over extract_slice preserves parent stride 64 (not dense 16).
func.func @dps_chain(%A: tensor<128x64xf32>, %B: tensor<64x16xf32>) -> tensor<16x64xf32> {
  %s = tensor.extract_slice %A[0, 0] [64, 16] [1, 1] : tensor<128x64xf32> to tensor<64x16xf32>
  %added = linalg.add ins(%B, %B : tensor<64x16xf32>, tensor<64x16xf32>)
                      outs(%s : tensor<64x16xf32>) -> tensor<64x16xf32> loc("dps.add")
  %e = tensor.empty() : tensor<16x64xf32>
  %tr = linalg.transpose ins(%added : tensor<64x16xf32>) outs(%e : tensor<16x64xf32>)
        permutation = [1, 0] loc("dps.tr")
  return %tr : tensor<16x64xf32>
}

// 3. Non-loop insert_slice into a sliced destination preserves parent stride 64.
func.func @nonloop_insert(%A: tensor<128x64xf32>, %tile: tensor<32x16xf32>) -> tensor<16x64xf32> {
  %s = tensor.extract_slice %A[0, 0] [64, 16] [1, 1] : tensor<128x64xf32> to tensor<64x16xf32>
  %u = tensor.insert_slice %tile into %s[0, 0] [32, 16] [1, 1]
      : tensor<32x16xf32> into tensor<64x16xf32>
  %e = tensor.empty() : tensor<16x64xf32>
  %tr = linalg.transpose ins(%u : tensor<64x16xf32>) outs(%e : tensor<16x64xf32>)
        permutation = [1, 0] loc("ins.tr")
  return %tr : tensor<16x64xf32>
}

// 4a. scf.if yielding mismatched strides (slice stride 64 vs dense 16) -> unsupported-slice-chain.
func.func @if_mismatch(%cond: i1, %A: tensor<128x64xf32>, %D: tensor<64x16xf32>) -> tensor<16x64xf32> {
  %v = scf.if %cond -> (tensor<64x16xf32>) {
    %s = tensor.extract_slice %A[0, 0] [64, 16] [1, 1] : tensor<128x64xf32> to tensor<64x16xf32>
    scf.yield %s : tensor<64x16xf32>
  } else {
    scf.yield %D : tensor<64x16xf32>
  }
  %e = tensor.empty() : tensor<16x64xf32>
  %tr = linalg.transpose ins(%v : tensor<64x16xf32>) outs(%e : tensor<16x64xf32>)
        permutation = [1, 0] loc("if_mismatch.tr")
  return %tr : tensor<16x64xf32>
}

// 4b. scf.if yielding matching slice strides (both stride 64) -> preserves stride 64.
func.func @if_match(%cond: i1, %A: tensor<128x64xf32>, %B: tensor<128x64xf32>) -> tensor<16x64xf32> {
  %v = scf.if %cond -> (tensor<64x16xf32>) {
    %s1 = tensor.extract_slice %A[0, 0] [64, 16] [1, 1] : tensor<128x64xf32> to tensor<64x16xf32>
    scf.yield %s1 : tensor<64x16xf32>
  } else {
    %s2 = tensor.extract_slice %B[0, 0] [64, 16] [1, 1] : tensor<128x64xf32> to tensor<64x16xf32>
    scf.yield %s2 : tensor<64x16xf32>
  }
  %e = tensor.empty() : tensor<16x64xf32>
  %tr = linalg.transpose ins(%v : tensor<64x16xf32>) outs(%e : tensor<16x64xf32>)
        permutation = [1, 0] loc("if_match.tr")
  return %tr : tensor<16x64xf32>
}

// 5. expand_shape over a sliced scf.for iter_arg -> unsupported-slice-chain.
func.func @expand_over_iter_arg(%A: tensor<128x64xf32>) -> tensor<128x4x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %s = tensor.extract_slice %A[0, 0] [128, 32] [1, 1] : tensor<128x64xf32> to tensor<128x32xf32>
  %e0 = tensor.empty() : tensor<128x4x8xf32>
  %r:2 = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %s, %out = %e0) -> (tensor<128x32xf32>, tensor<128x4x8xf32>) {
    %exp = tensor.expand_shape %acc [[0], [1, 2]] output_shape [128, 4, 8]
        : tensor<128x32xf32> into tensor<128x4x8xf32>
    %c = linalg.copy ins(%exp : tensor<128x4x8xf32>) outs(%out : tensor<128x4x8xf32>)
        -> tensor<128x4x8xf32> loc("expand_iter.copy")
    scf.yield %acc, %c : tensor<128x32xf32>, tensor<128x4x8xf32>
  }
  return %r#1 : tensor<128x4x8xf32>
}

// 6. Consumer reading the OpResult of an scf.for initialized from a slice -> preserves parent stride 64.
func.func @for_result_slice(%A: tensor<128x64xf32>) -> tensor<16x64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %s = tensor.extract_slice %A[0, 0] [64, 16] [1, 1] : tensor<128x64xf32> to tensor<64x16xf32>
  %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %s) -> (tensor<64x16xf32>) {
    %u = linalg.add ins(%acc, %acc : tensor<64x16xf32>, tensor<64x16xf32>)
                    outs(%acc : tensor<64x16xf32>) -> tensor<64x16xf32>
    scf.yield %u : tensor<64x16xf32>
  }
  %e = tensor.empty() : tensor<16x64xf32>
  %tr = linalg.transpose ins(%res : tensor<64x16xf32>) outs(%e : tensor<16x64xf32>)
        permutation = [1, 0] loc("for_res.tr")
  return %tr : tensor<16x64xf32>
}

// CHECK-LABEL: "loc": "loc(\"k_tiled.mm\")"
// CHECK:       "innermost_coeff": 64
// CHECK:       "verdict": "non-contiguous"
// CHECK:       "innermost_coeff": 96
// CHECK:       "verdict": "non-contiguous"
// CHECK:       "innermost_coeff": 0
// CHECK:       "layout_source": "slice-chain-root"
// CHECK:       "verdict": "invariant"

// CHECK-LABEL: "loc": "loc(\"dps.tr\")"
// CHECK:       "innermost_coeff": 64
// CHECK:       "layout_source": "slice-chain-root"
// CHECK:       "verdict": "non-contiguous"

// CHECK-LABEL: "loc": "loc(\"ins.tr\")"
// CHECK:       "innermost_coeff": 64
// CHECK:       "layout_source": "slice-chain-root"
// CHECK:       "verdict": "non-contiguous"

// CHECK-LABEL: "loc": "loc(\"if_mismatch.tr\")"
// CHECK:       "verdict": "unsupported-slice-chain"

// CHECK-LABEL: "loc": "loc(\"if_match.tr\")"
// CHECK:       "innermost_coeff": 64
// CHECK:       "layout_source": "slice-chain-root"
// CHECK:       "verdict": "non-contiguous"

// CHECK-LABEL: "loc": "loc(\"expand_iter.copy\")"
// CHECK:       "verdict": "unsupported-slice-chain"

// CHECK-LABEL: "loc": "loc(\"for_res.tr\")"
// CHECK:       "innermost_coeff": 64
// CHECK:       "layout_source": "slice-chain-root"
// CHECK:       "verdict": "non-contiguous"
