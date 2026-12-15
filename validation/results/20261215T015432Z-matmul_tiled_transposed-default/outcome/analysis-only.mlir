"builtin.module"() ({
  "func.func"() <{arg_attrs = [{bufferization.access = "read"}, {bufferization.access = "read"}, {bufferization.access = "read-write"}], function_type = (tensor<128x64xf32>, tensor<128x96xf32>, tensor<64x96xf32>) -> tensor<64x96xf32>, sym_name = "matmul_tiled_transposed"}> ({
  ^bb0(%arg0: tensor<128x64xf32> loc("lhs_At_128x64"), %arg1: tensor<128x96xf32> loc("rhs_B_128x96"), %arg2: tensor<64x96xf32> loc("out_C_64x96")):
    %0 = "arith.constant"() <{value = 0 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":22:10)
    %1 = "arith.constant"() <{value = 16 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":23:10)
    %2 = "arith.constant"() <{value = 24 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":24:10)
    %3 = "arith.constant"() <{value = 64 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":25:10)
    %4 = "arith.constant"() <{value = 96 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":26:10)
    %5 = "scf.for"(%0, %3, %1, %arg2) ({
    ^bb0(%arg3: index loc("kernel/matmul_tiled_transposed.mlir":28:18), %arg4: tensor<64x96xf32> loc("kernel/matmul_tiled_transposed.mlir":29:17)):
      %6 = "scf.for"(%0, %4, %2, %arg4) ({
      ^bb0(%arg5: index loc("kernel/matmul_tiled_transposed.mlir":30:22), %arg6: tensor<64x96xf32> loc("kernel/matmul_tiled_transposed.mlir":31:19)):
        %7 = "tensor.extract_slice"(%arg0, %arg3) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_offsets = array<i64: 0, -9223372036854775808>, static_sizes = array<i64: 128, 16>, static_strides = array<i64: 1, 1>}> {__inplace_operands_attr__ = ["true", "none"]} : (tensor<128x64xf32>, index) -> tensor<128x16xf32> loc("tile.lhsT_128x16")
        %8 = "tensor.extract_slice"(%arg1, %arg5) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_offsets = array<i64: 0, -9223372036854775808>, static_sizes = array<i64: 128, 24>, static_strides = array<i64: 1, 1>}> {__inplace_operands_attr__ = ["true", "none"]} : (tensor<128x96xf32>, index) -> tensor<128x24xf32> loc("tile.rhs_128x24")
        %9 = "tensor.extract_slice"(%arg6, %arg3, %arg5) <{operandSegmentSizes = array<i32: 1, 2, 0, 0>, static_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_sizes = array<i64: 16, 24>, static_strides = array<i64: 1, 1>}> {__inplace_operands_attr__ = ["true", "none", "none"]} : (tensor<64x96xf32>, index, index) -> tensor<16x24xf32> loc("tile.out_16x24")
        %10 = "linalg.matmul"(%7, %8, %9) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], operandSegmentSizes = array<i32: 2, 1>}> ({
        ^bb0(%arg7: f32 loc(unknown), %arg8: f32 loc(unknown), %arg9: f32 loc(unknown)):
          %12 = "arith.mulf"(%arg7, %arg8) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc(unknown)
          %13 = "arith.addf"(%arg9, %12) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc(unknown)
          "linalg.yield"(%13) : (f32) -> () loc(unknown)
        }) {__inplace_operands_attr__ = ["true", "true", "true"], operand_tags = ["tile.lhsT_128x16", "tile.rhs_128x24", "tile.out_16x24"]} : (tensor<128x16xf32>, tensor<128x24xf32>, tensor<16x24xf32>) -> tensor<16x24xf32> loc("matmul_tiled_transposed.mm")
        %11 = "tensor.insert_slice"(%10, %arg6, %arg3, %arg5) <{operandSegmentSizes = array<i32: 1, 1, 2, 0, 0>, static_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_sizes = array<i64: 16, 24>, static_strides = array<i64: 1, 1>}> {__inplace_operands_attr__ = ["true", "true", "none", "none"]} : (tensor<16x24xf32>, tensor<64x96xf32>, index, index) -> tensor<64x96xf32> loc("tile.insert_16x24")
        "scf.yield"(%11) {__inplace_operands_attr__ = ["true"]} : (tensor<64x96xf32>) -> () loc("kernel/matmul_tiled_transposed.mlir":51:7)
      }) {__inplace_operands_attr__ = ["none", "none", "none", "true"]} : (index, index, index, tensor<64x96xf32>) -> tensor<64x96xf32> loc("tile.loop_n")
      "scf.yield"(%6) {__inplace_operands_attr__ = ["true"]} : (tensor<64x96xf32>) -> () loc("kernel/matmul_tiled_transposed.mlir":53:5)
    }) {__inplace_operands_attr__ = ["none", "none", "none", "true"]} : (index, index, index, tensor<64x96xf32>) -> tensor<64x96xf32> loc("tile.loop_m")
    "func.return"(%5) {__equivalent_func_args__ = [2], __inplace_operands_attr__ = ["true"]} : (tensor<64x96xf32>) -> () loc("kernel/matmul_tiled_transposed.mlir":56:3)
  }) : () -> () loc("matmul_tiled_transposed")
}) : () -> () loc("kernel/matmul_tiled_transposed.mlir":0:0)
