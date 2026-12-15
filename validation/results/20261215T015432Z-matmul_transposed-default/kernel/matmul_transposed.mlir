// matmul_transposed.mlir - transposed-LHS partner of matmul_plain.mlir
//
// PURPOSE
//   Flips only the LHS operand's indexing map from (m, k) to (k, m) relative to
//   matmul_plain.mlir while keeping M, N, K, element type, operand roles, op count,
//   and SODA-OPT op count (2*M*N*K = 1572864) unchanged.
//
//   Transposing the LHS (not RHS) flips one operand from contiguous to non-contiguous
//   (plain RHS (k, n) is already non-contiguous with coeff 96). The transpose is
//   carried directly in linalg.matmul's indexing_maps so no separate linalg.transpose
//   op can fold away before bufferization. Operand shapes (128x64, 128x96, 64x96)
//   are pairwise distinct for structural join verification.
//
// PREDICTIONS (under assumed layout = row-major identity, innermost iter dim = k = d2)
//   operand 0  LHS  (k, m)  over 128x64 : offset = 64*k + m ; coeff(k) = 64 -> non-contiguous
//   operand 1  RHS  (k, n)  over 128x96 : offset = 96*k + n ; coeff(k) = 96 -> non-contiguous
//   operand 2  OUT  (m, n)  over 64x96  : offset = 96*m + n ; coeff(k) =  0 -> invariant

func.func @matmul_transposed(%At: tensor<128x64xf32> loc("lhs_At_128x64"),
                             %B:  tensor<128x96xf32> loc("rhs_B_128x96"),
                             %C:  tensor<64x96xf32>  loc("out_C_64x96"))
    -> tensor<64x96xf32> {
  %0 = linalg.matmul
      indexing_maps = [affine_map<(m, n, k) -> (k, m)>,
                       affine_map<(m, n, k) -> (k, n)>,
                       affine_map<(m, n, k) -> (m, n)>]
      ins(%At, %B : tensor<128x64xf32>, tensor<128x96xf32>)
      outs(%C : tensor<64x96xf32>)
      {operand_tags = ["lhs_At_128x64", "rhs_B_128x96", "out_C_64x96"]}
      -> tensor<64x96xf32> loc("matmul_transposed.mm")
  return %0 : tensor<64x96xf32>
} loc("matmul_transposed")
