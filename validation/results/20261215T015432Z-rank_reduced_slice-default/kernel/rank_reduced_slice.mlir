// Validation kernel: rank-reducing extract_slice dropping the innermost dimension.
// Dropping dim 2 of tensor<4x32x64xf32> leaves strides [2048, 64]; an identity read
// over the 4x32 slice is therefore strided by 64 (non-contiguous), which map-only
// analysis would misclassify as contiguous.
func.func @rank_reduced_slice(%A: tensor<4x32x64xf32> loc("arg_A_4x32x64"),
                              %C: tensor<4x32xf32> loc("arg_C_4x32"))
    -> tensor<4x32xf32> {
  %s = tensor.extract_slice %A[0, 0, 5] [4, 32, 1] [1, 1, 1]
      : tensor<4x32x64xf32> to tensor<4x32xf32> loc("slice_A_4x32")
  %0 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"],
      operand_tags = ["slice_A_4x32", "out_C_4x32"]}
      ins(%s : tensor<4x32xf32>) outs(%C : tensor<4x32xf32>) {
  ^bb0(%a: f32, %c: f32):
    %r = arith.addf %a, %c : f32
    linalg.yield %r : f32
  } -> tensor<4x32xf32> loc("rank_reduced_slice.op")
  return %0 : tensor<4x32xf32>
} loc("rank_reduced_slice")
