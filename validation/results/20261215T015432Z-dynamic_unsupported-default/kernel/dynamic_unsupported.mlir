// Validation kernel: dynamic inner dimension (unsupported-dynamic-shape).
// Inner extent is dynamic (64x?), so row-major stride[0] is unknown statically.
// Exercises clean not-scored routing when static prediction reports unsupported-dynamic-shape.
func.func @dynamic_unsupported(%A: tensor<64x?xf32> loc("arg_A_64xDyn"),
                               %C: tensor<64x?xf32> loc("arg_C_64xDyn"))
    -> tensor<64x?xf32> {
  %0 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"],
      operand_tags = ["in_A_64xDyn", "out_C_64xDyn"]}
      ins(%A : tensor<64x?xf32>) outs(%C : tensor<64x?xf32>) {
  ^bb0(%a: f32, %c: f32):
    %r = arith.addf %a, %c : f32
    linalg.yield %r : f32
  } -> tensor<64x?xf32> loc("dynamic_unsupported.op")
  return %0 : tensor<64x?xf32>
} loc("dynamic_unsupported")
