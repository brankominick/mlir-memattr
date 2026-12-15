"builtin.module"() ({
  "func.func"() <{function_type = (memref<64x?xf32, strided<[?, ?], offset: ?>>, memref<64x?xf32, strided<[?, ?], offset: ?>>) -> memref<64x?xf32, strided<[?, ?], offset: ?>>, sym_name = "dynamic_unsupported"}> ({
  ^bb0(%arg0: memref<64x?xf32, strided<[?, ?], offset: ?>> loc("arg_A_64xDyn"), %arg1: memref<64x?xf32, strided<[?, ?], offset: ?>> loc("arg_C_64xDyn")):
    "linalg.generic"(%arg0, %arg1) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg2: f32 loc("kernel/dynamic_unsupported.mlir":13:8), %arg3: f32 loc("kernel/dynamic_unsupported.mlir":13:17)):
      %0 = "arith.addf"(%arg2, %arg3) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc("kernel/dynamic_unsupported.mlir":14:10)
      "linalg.yield"(%0) : (f32) -> () loc("kernel/dynamic_unsupported.mlir":15:5)
    }) {operand_tags = ["in_A_64xDyn", "out_C_64xDyn"]} : (memref<64x?xf32, strided<[?, ?], offset: ?>>, memref<64x?xf32, strided<[?, ?], offset: ?>>) -> () loc("dynamic_unsupported.op")
    "func.return"(%arg1) : (memref<64x?xf32, strided<[?, ?], offset: ?>>) -> () loc("kernel/dynamic_unsupported.mlir":17:3)
  }) : () -> () loc("dynamic_unsupported")
}) : () -> () loc("kernel/dynamic_unsupported.mlir":0:0)
