// matmul_tiled_transposed.mlir - tiled transposed-LHS matmul (slice-chain validation)
//
// PURPOSE
//   Exercises follow-slice-chain=true stride composition and operand-identity join
//   through scf.for iter_args, tensor.extract_slice, and tensor.insert_slice.
//   A map-only analysis sees only the 128x16 / 128x24 / 16x24 tile shapes; tracing
//   extract_slice recovers the parent tensor strides (64, 96, 96).
//
//   Tile sizes are unequal (16x24, full K = 128) with no partial tiles (64 % 16 == 0,
//   96 % 24 == 0), keeping inner operand shapes (128x16, 128x24, 16x24) pairwise
//   distinct for structural join verification.
//
// SLICE GEOMETRY (parent row-major strides -> expected memref.subview layouts)
//   operand 0  LHS slice %At[0, m][128, 16][1, 1] of 128x64 -> strided<[64, 1], offset: ?>, coeff(k) = 64
//   operand 1  RHS slice %B[0, n][128, 24][1, 1]  of 128x96 -> strided<[96, 1], offset: ?>, coeff(k) = 96
//   operand 2  OUT slice %acc[m, n][16, 24][1, 1] of 64x96  -> strided<[96, 1], offset: ?>, coeff(k) =  0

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
