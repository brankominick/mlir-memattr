"builtin.module"() ({
  "func.func"() <{arg_attrs = [{bufferization.access = "read"}, {bufferization.access = "read"}], function_type = (tensor<16x32xf32>, tensor<32x16xf32>) -> (tensor<32x16xf32>, tensor<32x16xf32>), sym_name = "out_of_place_copy"}> ({
  ^bb0(%arg0: tensor<16x32xf32> loc("arg_A_16x32"), %arg1: tensor<32x16xf32> loc("arg_C_32x16")):
    %0 = "linalg.generic"(%arg0, %arg1) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg2: f32 loc("kernel/out_of_place_copy.mlir":13:8), %arg3: f32 loc("kernel/out_of_place_copy.mlir":13:17)):
      %1 = "arith.addf"(%arg2, %arg3) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc("kernel/out_of_place_copy.mlir":14:10)
      "linalg.yield"(%1) : (f32) -> () loc("kernel/out_of_place_copy.mlir":15:5)
    }) {__inplace_operands_attr__ = ["true", "false"], operand_tags = ["in_A_16x32", "out_C_32x16"]} : (tensor<16x32xf32>, tensor<32x16xf32>) -> tensor<32x16xf32> loc("out_of_place_copy.op")
    "func.return"(%0, %arg1) {__equivalent_func_args__ = [-1, 1], __inplace_operands_attr__ = ["true", "true"]} : (tensor<32x16xf32>, tensor<32x16xf32>) -> () loc("kernel/out_of_place_copy.mlir":17:3)
  }) : () -> () loc("out_of_place_copy")
}) : () -> () loc("kernel/out_of_place_copy.mlir":0:0)
