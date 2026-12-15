"builtin.module"() ({
  "func.func"() <{arg_attrs = [{bufferization.access = "read"}, {bufferization.access = "read-write"}], function_type = (tensor<4x32x64xf32>, tensor<4x32xf32>) -> tensor<4x32xf32>, sym_name = "rank_reduced_slice"}> ({
  ^bb0(%arg0: tensor<4x32x64xf32> loc("arg_A_4x32x64"), %arg1: tensor<4x32xf32> loc("arg_C_4x32")):
    %0 = "tensor.extract_slice"(%arg0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0, 0, 5>, static_sizes = array<i64: 4, 32, 1>, static_strides = array<i64: 1, 1, 1>}> {__inplace_operands_attr__ = ["true"]} : (tensor<4x32x64xf32>) -> tensor<4x32xf32> loc("slice_A_4x32")
    %1 = "linalg.generic"(%0, %arg1) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg2: f32 loc("kernel/rank_reduced_slice.mlir":16:8), %arg3: f32 loc("kernel/rank_reduced_slice.mlir":16:17)):
      %2 = "arith.addf"(%arg2, %arg3) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc("kernel/rank_reduced_slice.mlir":17:10)
      "linalg.yield"(%2) : (f32) -> () loc("kernel/rank_reduced_slice.mlir":18:5)
    }) {__inplace_operands_attr__ = ["true", "true"], operand_tags = ["slice_A_4x32", "out_C_4x32"]} : (tensor<4x32xf32>, tensor<4x32xf32>) -> tensor<4x32xf32> loc("rank_reduced_slice.op")
    "func.return"(%1) {__equivalent_func_args__ = [1], __inplace_operands_attr__ = ["true"]} : (tensor<4x32xf32>) -> () loc("kernel/rank_reduced_slice.mlir":20:3)
  }) : () -> () loc("rank_reduced_slice")
}) : () -> () loc("kernel/rank_reduced_slice.mlir":0:0)
