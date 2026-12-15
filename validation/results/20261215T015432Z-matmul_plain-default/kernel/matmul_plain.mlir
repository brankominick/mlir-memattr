// matmul_plain.mlir - matched-pair partner of matmul_transposed.mlir
//
// PURPOSE
//   Keep M, N, K fixed so that this file and matmul_transposed.mlir differ only in LHS operand's
//   indexing map and shape. Element type, iteration-space extents, operand roles, op count 
//   remain the same.
//
//   Because M, N, K are identical across the pair, the SODA-OPT op-count baseline
//   A = 2*M*N*K = 2*64*96*128 = 1572864 is identical for both kernels.
//
// PREDICTIONS (under assumed layout = row-major identity, innermost iter dim = k = d2)
//   operand 0  LHS  (m, k)  over 64x128 : offset = 128*m + k ; coeff(k) = 1   -> contiguous
//   operand 1  RHS  (k, n)  over 128x96 : offset =  96*k + n ; coeff(k) = 96  -> non-contiguous
//   operand 2  OUT  (m, n)  over 64x96  : offset =  96*m + n ; coeff(k) = 0   -> invariant

func.func @matmul_plain(%A: tensor<64x128xf32> loc("lhs_A_64x128"),
                        %B: tensor<128x96xf32> loc("rhs_B_128x96"),
                        %C: tensor<64x96xf32>  loc("out_C_64x96"))
    -> tensor<64x96xf32> {
  %0 = linalg.matmul
      indexing_maps = [affine_map<(m, n, k) -> (m, k)>,
                       affine_map<(m, n, k) -> (k, n)>,
                       affine_map<(m, n, k) -> (m, n)>]
      ins(%A, %B : tensor<64x128xf32>, tensor<128x96xf32>)
      outs(%C : tensor<64x96xf32>)
      {operand_tags = ["lhs_A_64x128", "rhs_B_128x96", "out_C_64x96"]}
      -> tensor<64x96xf32> loc("matmul_plain.mm")
  return %0 : tensor<64x96xf32>
} loc("matmul_plain")
