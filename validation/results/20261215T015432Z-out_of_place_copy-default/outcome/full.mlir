"builtin.module"() ({
  "func.func"() <{function_type = (memref<16x32xf32, strided<[?, ?], offset: ?>>, memref<32x16xf32, strided<[?, ?], offset: ?>>) -> (memref<32x16xf32>, memref<32x16xf32, strided<[?, ?], offset: ?>>), sym_name = "out_of_place_copy"}> ({
  ^bb0(%arg0: memref<16x32xf32, strided<[?, ?], offset: ?>> loc("arg_A_16x32"), %arg1: memref<32x16xf32, strided<[?, ?], offset: ?>> loc("arg_C_32x16")):
    %0 = "memref.alloc"() <{alignment = 64 : i64, operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<32x16xf32> loc("out_of_place_copy.op")
    "memref.copy"(%arg1, %0) : (memref<32x16xf32, strided<[?, ?], offset: ?>>, memref<32x16xf32>) -> () loc("out_of_place_copy.op")
    "linalg.generic"(%arg0, %0) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg2: f32 loc("kernel/out_of_place_copy.mlir":13:8), %arg3: f32 loc("kernel/out_of_place_copy.mlir":13:17)):
      %2 = "arith.addf"(%arg2, %arg3) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc("kernel/out_of_place_copy.mlir":14:10)
      "linalg.yield"(%2) : (f32) -> () loc("kernel/out_of_place_copy.mlir":15:5)
    }) {operand_tags = ["in_A_16x32", "out_C_32x16"]} : (memref<16x32xf32, strided<[?, ?], offset: ?>>, memref<32x16xf32>) -> () loc("out_of_place_copy.op")
    %1 = "memref.cast"(%0) : (memref<32x16xf32>) -> memref<32x16xf32, strided<[?, ?], offset: ?>> loc("out_of_place_copy.op")
    "func.return"(%0, %arg1) : (memref<32x16xf32>, memref<32x16xf32, strided<[?, ?], offset: ?>>) -> () loc("kernel/out_of_place_copy.mlir":17:3)
  }) : () -> () loc("out_of_place_copy")
}) : () -> () loc("kernel/out_of_place_copy.mlir":0:0)
