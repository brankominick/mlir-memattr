// Tiled-transposed kernel under both analysis modes.
//
// Map-only applies the assumed layout to the tile's own shape and is wrong
// by 4x on both slice operands, since 16 and 64 are both
// non-contiguous. Following the extract_slice chain applies the assumed layout to the parent
// and recovers the strides One-Shot Bufferization later materializes:
// memref.subview ... strided<[64, 1]>, strided<[96, 1]>, strided<[96, 1]>
// RUN: prediction-opt %s -contiguity-snapshot="snapshot-file=%t.maponly.json" -o /dev/null
// RUN: FileCheck --check-prefix=MAPONLY --input-file=%t.maponly.json %s
// RUN: prediction-opt %s -contiguity-snapshot="snapshot-file=%t.chain.json follow-slice-chain=true" -o /dev/null
// RUN: FileCheck --check-prefix=CHAIN --input-file=%t.chain.json %s

func.func @matmul_tiled_transposed(%At: tensor<128x64xf32> loc("lhs_At_128x64"),
                                   %B:  tensor<128x96xf32> loc("rhs_B_128x96"),
                                   %C:  tensor<64x96xf32>  loc("out_C_64x96"))
    -> tensor<64x96xf32> {
  %c0  = arith.constant 0  : index
  %c16 = arith.constant 16 : index
  %c24 = arith.constant 24 : index
  %c64 = arith.constant 64 : index
  %c96 = arith.constant 96 : index

  %res = scf.for %m = %c0 to %c64 step %c16
      iter_args(%accM = %C) -> (tensor<64x96xf32>) {
    %inner = scf.for %n = %c0 to %c96 step %c24
        iter_args(%accN = %accM) -> (tensor<64x96xf32>) {

      %lhsT = tensor.extract_slice %At[0, %m] [128, 16] [1, 1]
          : tensor<128x64xf32> to tensor<128x16xf32> loc("tile.lhsT_128x16")
      %rhs  = tensor.extract_slice %B[0, %n] [128, 24] [1, 1]
          : tensor<128x96xf32> to tensor<128x24xf32> loc("tile.rhs_128x24")
      %out  = tensor.extract_slice %accN[%m, %n] [16, 24] [1, 1]
          : tensor<64x96xf32> to tensor<16x24xf32> loc("tile.out_16x24")

      %mm = linalg.matmul
          indexing_maps = [affine_map<(m, n, k) -> (k, m)>,
                           affine_map<(m, n, k) -> (k, n)>,
                           affine_map<(m, n, k) -> (m, n)>]
          ins(%lhsT, %rhs : tensor<128x16xf32>, tensor<128x24xf32>)
          outs(%out : tensor<16x24xf32>)
          {operand_tags = ["tile.lhsT_128x16", "tile.rhs_128x24", "tile.out_16x24"]}
          -> tensor<16x24xf32> loc("matmul_tiled_transposed.mm")

      %upd = tensor.insert_slice %mm into %accN[%m, %n] [16, 24] [1, 1]
          : tensor<16x24xf32> into tensor<64x96xf32> loc("tile.insert_16x24")
      scf.yield %upd : tensor<64x96xf32>
    } loc("tile.loop_n")
    scf.yield %inner : tensor<64x96xf32>
  } loc("tile.loop_m")

  return %res : tensor<64x96xf32>
} loc("matmul_tiled_transposed")

// MAPONLY-NOT: "follow_slice_chain"
// MAPONLY:     "innermost_coeff": 16
// MAPONLY:     "innermost_coeff": 24
// MAPONLY:     "innermost_coeff": 0
// MAPONLY:     "schema": "prediction.snapshot/v1"

// CHAIN:      "follow_slice_chain": true
// LHS tile 128x16 of a 128x64 parent: row spacing 64, as the subview prints.
// CHAIN:      "chain_depth": 1
// CHAIN-NEXT: "indexing_map": "(d0, d1, d2) -> (d2, d0)"
// CHAIN-NEXT: "innermost_coeff": 64
// CHAIN:      "layout_source": "slice-chain-root"
// Each operand_tags entry lands in its own operand's record, in operand order.
// CHAIN:      "tag": "tile.lhsT_128x16"
// CHAIN-NEXT: "verdict": "non-contiguous"
// RHS tile 128x24 of a 128x96 parent.
// CHAIN:      "chain_depth": 1
// CHAIN-NEXT: "indexing_map": "(d0, d1, d2) -> (d2, d1)"
// CHAIN-NEXT: "innermost_coeff": 96
// CHAIN:      "tag": "tile.rhs_128x24"
// CHAIN-NEXT: "verdict": "non-contiguous"
// OUT tile 16x24 of the 64x96 iter_arg: does not move in k.
// CHAIN:      "chain_depth": 1
// CHAIN-NEXT: "indexing_map": "(d0, d1, d2) -> (d0, d1)"
// CHAIN-NEXT: "innermost_coeff": 0
// CHAIN:      "tag": "tile.out_16x24"
// CHAIN-NEXT: "verdict": "invariant"
// CHAIN:      "schema": "prediction.snapshot/v2"