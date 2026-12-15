"builtin.module"() ({
  "func.func"() <{function_type = (memref<4x32x64xf32, strided<[?, ?, ?], offset: ?>>, memref<4x32xf32, strided<[?, ?], offset: ?>>) -> memref<4x32xf32, strided<[?, ?], offset: ?>>, sym_name = "rank_reduced_slice"}> ({
  ^bb0(%arg0: memref<4x32x64xf32, strided<[?, ?, ?], offset: ?>> loc("arg_A_4x32x64"), %arg1: memref<4x32xf32, strided<[?, ?], offset: ?>> loc("arg_C_4x32")):
    %0 = "memref.subview"(%arg0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0, 0, 5>, static_sizes = array<i64: 4, 32, 1>, static_strides = array<i64: 1, 1, 1>}> : (memref<4x32x64xf32, strided<[?, ?, ?], offset: ?>>) -> memref<4x32xf32, strided<[?, ?], offset: ?>> loc("slice_A_4x32")
    "linalg.generic"(%0, %arg1) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg2: f32 loc("kernel/rank_reduced_slice.mlir":16:8), %arg3: f32 loc("kernel/rank_reduced_slice.mlir":16:17)):
      %1 = "arith.addf"(%arg2, %arg3) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc("kernel/rank_reduced_slice.mlir":17:10)
      "linalg.yield"(%1) : (f32) -> () loc("kernel/rank_reduced_slice.mlir":18:5)
    }) {operand_tags = ["slice_A_4x32", "out_C_4x32"]} : (memref<4x32xf32, strided<[?, ?], offset: ?>>, memref<4x32xf32, strided<[?, ?], offset: ?>>) -> () loc("rank_reduced_slice.op")
    "func.return"(%arg1) : (memref<4x32xf32, strided<[?, ?], offset: ?>>) -> () loc("kernel/rank_reduced_slice.mlir":20:3)
  }) : () -> () loc("rank_reduced_slice")
}) : () -> () loc("kernel/rank_reduced_slice.mlir":0:0)
