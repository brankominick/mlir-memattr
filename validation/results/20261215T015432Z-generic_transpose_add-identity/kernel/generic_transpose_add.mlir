// Validation kernel: linalg.generic fused transpose-add (2D parallel).
// Exercises generic op parsing (non-named linalg op) with one transposed input,
// one contiguous input, and one contiguous output.
#tr = affine_map<(d0, d1) -> (d1, d0)>
#id = affine_map<(d0, d1) -> (d0, d1)>

func.func @generic_transpose_add(%A: tensor<96x64xf32> loc("arg_A_96x64"),
                                 %B: tensor<64x96xf32> loc("arg_B_64x96"),
                                 %C: tensor<64x96xf32> loc("arg_C_64x96"))
    -> tensor<64x96xf32> {
  %0 = linalg.generic {
      indexing_maps = [#tr, #id, #id],
      iterator_types = ["parallel", "parallel"],
      operand_tags = ["in_A_96x64", "in_B_64x96", "out_C_64x96"]}
      ins(%A, %B : tensor<96x64xf32>, tensor<64x96xf32>)
      outs(%C : tensor<64x96xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %s = arith.addf %a, %b : f32
    linalg.yield %s : f32
  } -> tensor<64x96xf32> loc("generic_transpose_add.op")
  return %0 : tensor<64x96xf32>
} loc("generic_transpose_add")
