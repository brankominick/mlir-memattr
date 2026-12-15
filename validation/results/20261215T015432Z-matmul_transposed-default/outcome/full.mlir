"builtin.module"() ({
  "func.func"() <{function_type = (memref<128x64xf32, strided<[?, ?], offset: ?>>, memref<128x96xf32, strided<[?, ?], offset: ?>>, memref<64x96xf32, strided<[?, ?], offset: ?>>) -> memref<64x96xf32, strided<[?, ?], offset: ?>>, sym_name = "matmul_transposed"}> ({
  ^bb0(%arg0: memref<128x64xf32, strided<[?, ?], offset: ?>> loc("lhs_At_128x64"), %arg1: memref<128x96xf32, strided<[?, ?], offset: ?>> loc("rhs_B_128x96"), %arg2: memref<64x96xf32, strided<[?, ?], offset: ?>> loc("out_C_64x96")):
    "linalg.matmul"(%arg0, %arg1, %arg2) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], operandSegmentSizes = array<i32: 2, 1>}> ({
    ^bb0(%arg3: f32 loc(unknown), %arg4: f32 loc(unknown), %arg5: f32 loc(unknown)):
      %0 = "arith.mulf"(%arg3, %arg4) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc(unknown)
      %1 = "arith.addf"(%arg5, %0) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc(unknown)
      "linalg.yield"(%1) : (f32) -> () loc(unknown)
    }) {operand_tags = ["lhs_At_128x64", "rhs_B_128x96", "out_C_64x96"]} : (memref<128x64xf32, strided<[?, ?], offset: ?>>, memref<128x96xf32, strided<[?, ?], offset: ?>>, memref<64x96xf32, strided<[?, ?], offset: ?>>) -> () loc("matmul_transposed.mm")
    "func.return"(%arg2) : (memref<64x96xf32, strided<[?, ?], offset: ?>>) -> () loc("kernel/matmul_transposed.mlir":31:3)
  }) : () -> () loc("matmul_transposed")
}) : () -> () loc("kernel/matmul_transposed.mlir":0:0)
