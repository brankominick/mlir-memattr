"builtin.module"() ({
  "func.func"() <{function_type = (memref<4x8xf32>, memref<8x4xf32>) -> (memref<8x4xf32>, memref<8x4xf32>), sym_name = "transpose_copy"}> ({
  ^bb0(%arg0: memref<4x8xf32> loc("arg_A_4x8"), %arg1: memref<8x4xf32> loc("arg_C_8x4")):
    %0 = "memref.alloc"() <{alignment = 64 : i64, operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<8x4xf32> loc("fixture.transpose")
    "memref.copy"(%arg1, %0) : (memref<8x4xf32>, memref<8x4xf32>) -> () loc("fixture.transpose")
    "linalg.generic"(%arg0, %0) <{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}> ({
    ^bb0(%arg2: f32 loc("out-of-place.mlir":14:8), %arg3: f32 loc("out-of-place.mlir":14:17)):
      %1 = "arith.addf"(%arg2, %arg3) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc("out-of-place.mlir":15:10)
      "linalg.yield"(%1) : (f32) -> () loc("out-of-place.mlir":16:5)
    }) {operand_tags = ["in_A_4x8", "out_C_8x4"]} : (memref<4x8xf32>, memref<8x4xf32>) -> () loc("fixture.transpose")
    "func.return"(%0, %arg1) : (memref<8x4xf32>, memref<8x4xf32>) -> () loc("out-of-place.mlir":18:3)
  }) : () -> () loc("out-of-place.mlir":6:1)
}) : () -> () loc("out-of-place.mlir":0:0)
