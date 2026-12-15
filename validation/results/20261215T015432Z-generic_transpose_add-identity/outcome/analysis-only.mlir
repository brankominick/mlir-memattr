"builtin.module"() ({
  "func.func"() <{arg_attrs = [{bufferization.access = "read"}, {bufferization.access = "read"}, {bufferization.access = "write"}], function_type = (tensor<96x64xf32>, tensor<64x96xf32>, tensor<64x96xf32>) -> tensor<64x96xf32>, sym_name = "generic_transpose_add"}> ({
  ^bb0(%arg0: tensor<96x64xf32> loc("arg_A_96x64"), %arg1: tensor<64x96xf32> loc("arg_B_64x96"), %arg2: tensor<64x96xf32> loc("arg_C_64x96")):
    %0 = "linalg.generic"(%arg0, %arg1, %arg2) <{indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%arg3: f32 loc("kernel/generic_transpose_add.mlir":17:8), %arg4: f32 loc("kernel/generic_transpose_add.mlir":17:17), %arg5: f32 loc("kernel/generic_transpose_add.mlir":17:26)):
      %1 = "arith.addf"(%arg3, %arg4) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc("kernel/generic_transpose_add.mlir":18:10)
      "linalg.yield"(%1) : (f32) -> () loc("kernel/generic_transpose_add.mlir":19:5)
    }) {__inplace_operands_attr__ = ["true", "true", "true"], operand_tags = ["in_A_96x64", "in_B_64x96", "out_C_64x96"]} : (tensor<96x64xf32>, tensor<64x96xf32>, tensor<64x96xf32>) -> tensor<64x96xf32> loc("generic_transpose_add.op")
    "func.return"(%0) {__equivalent_func_args__ = [2], __inplace_operands_attr__ = ["true"]} : (tensor<64x96xf32>) -> () loc("kernel/generic_transpose_add.mlir":21:3)
  }) : () -> () loc("generic_transpose_add")
}) : () -> () loc("kernel/generic_transpose_add.mlir":0:0)
