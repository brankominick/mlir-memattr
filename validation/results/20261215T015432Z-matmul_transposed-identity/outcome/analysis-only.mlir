"builtin.module"() ({
  "func.func"() <{arg_attrs = [{bufferization.access = "read"}, {bufferization.access = "read"}, {bufferization.access = "read-write"}], function_type = (tensor<128x64xf32>, tensor<128x96xf32>, tensor<64x96xf32>) -> tensor<64x96xf32>, sym_name = "matmul_transposed"}> ({
  ^bb0(%arg0: tensor<128x64xf32> loc("lhs_At_128x64"), %arg1: tensor<128x96xf32> loc("rhs_B_128x96"), %arg2: tensor<64x96xf32> loc("out_C_64x96")):
    %0 = "linalg.matmul"(%arg0, %arg1, %arg2) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%arg3: f32 loc(unknown), %arg4: f32 loc(unknown), %arg5: f32 loc(unknown)):
      %1 = "arith.mulf"(%arg3, %arg4) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc(unknown)
      %2 = "arith.addf"(%arg5, %1) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc(unknown)
      "linalg.yield"(%2) : (f32) -> () loc(unknown)
    }) {__inplace_operands_attr__ = ["true", "true", "true"], operand_tags = ["lhs_At_128x64", "rhs_B_128x96", "out_C_64x96"]} : (tensor<128x64xf32>, tensor<128x96xf32>, tensor<64x96xf32>) -> tensor<64x96xf32> loc("matmul_transposed.mm")
    "func.return"(%0) {__equivalent_func_args__ = [2], __inplace_operands_attr__ = ["true"]} : (tensor<64x96xf32>) -> () loc("kernel/matmul_transposed.mlir":31:3)
  }) : () -> () loc("matmul_transposed")
}) : () -> () loc("kernel/matmul_transposed.mlir":0:0)
