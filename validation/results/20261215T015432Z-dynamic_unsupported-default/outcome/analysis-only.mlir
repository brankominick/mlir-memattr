"builtin.module"() ({
  "func.func"() <{arg_attrs = [{bufferization.access = "read"}, {bufferization.access = "read-write"}], function_type = (tensor<64x?xf32>, tensor<64x?xf32>) -> tensor<64x?xf32>, sym_name = "dynamic_unsupported"}> ({
  ^bb0(%arg0: tensor<64x?xf32> loc("arg_A_64xDyn"), %arg1: tensor<64x?xf32> loc("arg_C_64xDyn")):
    %0 = "linalg.generic"(%arg0, %arg1) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg2: f32 loc("kernel/dynamic_unsupported.mlir":13:8), %arg3: f32 loc("kernel/dynamic_unsupported.mlir":13:17)):
      %1 = "arith.addf"(%arg2, %arg3) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc("kernel/dynamic_unsupported.mlir":14:10)
      "linalg.yield"(%1) : (f32) -> () loc("kernel/dynamic_unsupported.mlir":15:5)
    }) {__inplace_operands_attr__ = ["true", "true"], operand_tags = ["in_A_64xDyn", "out_C_64xDyn"]} : (tensor<64x?xf32>, tensor<64x?xf32>) -> tensor<64x?xf32> loc("dynamic_unsupported.op")
    "func.return"(%0) {__equivalent_func_args__ = [1], __inplace_operands_attr__ = ["true"]} : (tensor<64x?xf32>) -> () loc("kernel/dynamic_unsupported.mlir":17:3)
  }) : () -> () loc("dynamic_unsupported")
}) : () -> () loc("kernel/dynamic_unsupported.mlir":0:0)
