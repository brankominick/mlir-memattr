// Validation kernel: real out-of-place bufferization (inserted-copy resolution).
// %C is both mutated by linalg.generic (with its old value read in the body) and returned
// unmodified, forcing One-Shot Bufferize to allocate a fresh buffer and copy %C into it.
func.func @out_of_place_copy(%A: tensor<16x32xf32> loc("arg_A_16x32"),
                             %C: tensor<32x16xf32> loc("arg_C_32x16"))
    -> (tensor<32x16xf32>, tensor<32x16xf32>) {
  %0 = linalg.generic {
      indexing_maps = [affine_map<(i, j) -> (i, j)>,
                       affine_map<(i, j) -> (j, i)>],
      iterator_types = ["parallel", "parallel"],
      operand_tags = ["in_A_16x32", "out_C_32x16"]}
      ins(%A : tensor<16x32xf32>) outs(%C : tensor<32x16xf32>) {
  ^bb0(%a: f32, %c: f32):
    %s = arith.addf %a, %c : f32
    linalg.yield %s : f32
  } -> tensor<32x16xf32> loc("out_of_place_copy.op")
  return %0, %C : tensor<32x16xf32>, tensor<32x16xf32>
} loc("out_of_place_copy")
