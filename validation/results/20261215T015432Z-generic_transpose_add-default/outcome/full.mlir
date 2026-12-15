"builtin.module"() ({
  "func.func"() <{function_type = (memref<96x64xf32, strided<[?, ?], offset: ?>>, memref<64x96xf32, strided<[?, ?], offset: ?>>, memref<64x96xf32, strided<[?, ?], offset: ?>>) -> memref<64x96xf32, strided<[?, ?], offset: ?>>, sym_name = "generic_transpose_add"}> ({
  ^bb0(%arg0: memref<96x64xf32, strided<[?, ?], offset: ?>> loc("arg_A_96x64"), %arg1: memref<64x96xf32, strided<[?, ?], offset: ?>> loc("arg_B_64x96"), %arg2: memref<64x96xf32, strided<[?, ?], offset: ?>> loc("arg_C_64x96")):
    "linalg.generic"(%arg0, %arg1, %arg2) <{indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%arg3: f32 loc("kernel/generic_transpose_add.mlir":17:8), %arg4: f32 loc("kernel/generic_transpose_add.mlir":17:17), %arg5: f32 loc("kernel/generic_transpose_add.mlir":17:26)):
      %0 = "arith.addf"(%arg3, %arg4) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc("kernel/generic_transpose_add.mlir":18:10)
      "linalg.yield"(%0) : (f32) -> () loc("kernel/generic_transpose_add.mlir":19:5)
    }) {operand_tags = ["in_A_96x64", "in_B_64x96", "out_C_64x96"]} : (memref<96x64xf32, strided<[?, ?], offset: ?>>, memref<64x96xf32, strided<[?, ?], offset: ?>>, memref<64x96xf32, strided<[?, ?], offset: ?>>) -> () loc("generic_transpose_add.op")
    "func.return"(%arg2) : (memref<64x96xf32, strided<[?, ?], offset: ?>>) -> () loc("kernel/generic_transpose_add.mlir":21:3)
  }) : () -> () loc("generic_transpose_add")
}) : () -> () loc("kernel/generic_transpose_add.mlir":0:0)
