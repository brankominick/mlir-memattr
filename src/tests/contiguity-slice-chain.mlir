// Slice-chain composition beyond the single-slice tiled case
//
// RUN: prediction-opt %s -contiguity-snapshot="snapshot-file=%t.maponly.json" -o /dev/null
// RUN: FileCheck --check-prefix=MAPONLY --input-file=%t.maponly.json %s
// RUN: prediction-opt %s -contiguity-snapshot="snapshot-file=%t.chain.json follow-slice-chain=true" -o /dev/null
// RUN: FileCheck --check-prefix=CHAIN --input-file=%t.chain.json %s

func.func @two_level(%A: tensor<128x64xf32>) -> tensor<16x64xf32> {
  %s1 = tensor.extract_slice %A[0, 0] [128, 32] [1, 1]
      : tensor<128x64xf32> to tensor<128x32xf32>
  %s2 = tensor.extract_slice %s1[0, 0] [64, 16] [2, 1]
      : tensor<128x32xf32> to tensor<64x16xf32>
  %init = tensor.empty() : tensor<16x64xf32>
  %0 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%s2 : tensor<64x16xf32>) outs(%init : tensor<16x64xf32>) {
  ^bb0(%a: f32, %b: f32):
    linalg.yield %a : f32
  } -> tensor<16x64xf32> loc("two_level")
  return %0 : tensor<16x64xf32>
}

// Rank-reducing slice that drops the innermost dim of a 4x128x64 root: strides
// [8192, 64, 1] lose the 1 -> [8192, 64]. An identity read is then strided by 64.
// Map-only analysis sees a dense 4x128 operand and incorrectly calls it contiguous
func.func @rank_reducing(%A: tensor<4x128x64xf32>) -> tensor<4x128xf32> {
  %s = tensor.extract_slice %A[0, 0, 5] [4, 128, 1] [1, 1, 1]
      : tensor<4x128x64xf32> to tensor<4x128xf32>
  %init = tensor.empty() : tensor<4x128xf32>
  %0 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%s : tensor<4x128xf32>) outs(%init : tensor<4x128xf32>) {
  ^bb0(%a: f32, %b: f32):
    linalg.yield %a : f32
  } -> tensor<4x128xf32> loc("rank_reducing")
  return %0 : tensor<4x128xf32>
}

// A reshape whose source is a slice: its strides follow from the slice's
// non-identity strides through the reassociation, which analysis does not model.
func.func @expand_over_slice(%A: tensor<128x64xf32>) -> tensor<128x4x8xf32> {
  %s = tensor.extract_slice %A[0, 0] [128, 32] [1, 1]
      : tensor<128x64xf32> to tensor<128x32xf32>
  %e = tensor.expand_shape %s [[0], [1, 2]] output_shape [128, 4, 8]
      : tensor<128x32xf32> into tensor<128x4x8xf32>
  %init = tensor.empty() : tensor<128x4x8xf32>
  %0 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%e : tensor<128x4x8xf32>) outs(%init : tensor<128x4x8xf32>) {
  ^bb0(%a: f32, %b: f32):
    linalg.yield %a : f32
  } -> tensor<128x4x8xf32> loc("expand_over_slice")
  return %0 : tensor<128x4x8xf32>
}

// MAPONLY-LABEL: "loc": "loc(\"two_level\")"
// MAPONLY:       "innermost_coeff": 16
// MAPONLY-LABEL: "loc": "loc(\"rank_reducing\")"
// MAPONLY:       "innermost_coeff": 1
// MAPONLY-NEXT:  "iteration_coeffs"
// MAPONLY:       "verdict": "contiguous"
// MAPONLY-LABEL: "loc": "loc(\"expand_over_slice\")"
// MAPONLY:       "verdict": "contiguous"

// CHAIN-LABEL: "loc": "loc(\"two_level\")"
// CHAIN:       "assumed_strides": [
// CHAIN-NEXT:    128,
// CHAIN-NEXT:    1
// CHAIN:       "chain_depth": 2
// CHAIN-NEXT:  "indexing_map": "(d0, d1) -> (d1, d0)"
// CHAIN-NEXT:  "innermost_coeff": 128
// CHAIN:       "verdict": "non-contiguous"
// CHAIN-LABEL: "loc": "loc(\"rank_reducing\")"
// CHAIN:       "assumed_strides": [
// CHAIN-NEXT:    8192,
// CHAIN-NEXT:    64
// CHAIN:       "chain_depth": 1
// CHAIN-NEXT:  "indexing_map": "(d0, d1) -> (d0, d1)"
// CHAIN-NEXT:  "innermost_coeff": 64
// CHAIN:       "verdict": "non-contiguous"
// CHAIN-LABEL: "loc": "loc(\"expand_over_slice\")"
// CHAIN:       "verdict": "unsupported-slice-chain"