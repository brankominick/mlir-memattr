// Test fixture for the harness, not a validation kernel. The op's output %C is
// returned again after the op writes it, so One-Shot Bufferize must give operand 1 a
// new buffer: an allocation, plus a copy because the body reads %c. Operand 1 is also
// non-contiguous under the prediction ((i, j) -> (j, i) over 8x4: coeff(j) = 4), so
// its resolution exercises the new-buffer path end to end.
func.func @transpose_copy(%A: tensor<4x8xf32> loc("arg_A_4x8"),
                          %C: tensor<8x4xf32> loc("arg_C_8x4"))
    -> (tensor<8x4xf32>, tensor<8x4xf32>) {
  %0 = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>,
                                        affine_map<(i, j) -> (j, i)>],
                       iterator_types = ["parallel", "parallel"],
                       operand_tags = ["in_A_4x8", "out_C_8x4"]}
      ins(%A : tensor<4x8xf32>) outs(%C : tensor<8x4xf32>) {
  ^bb0(%a: f32, %c: f32):
    %s = arith.addf %a, %c : f32
    linalg.yield %s : f32
  } -> tensor<8x4xf32> loc("fixture.transpose")
  return %0, %C : tensor<8x4xf32>, tensor<8x4xf32>
}
