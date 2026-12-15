"builtin.module"() ({
  "func.func"() <{function_type = (memref<128x64xf32, strided<[?, ?], offset: ?>>, memref<128x96xf32, strided<[?, ?], offset: ?>>, memref<64x96xf32, strided<[?, ?], offset: ?>>) -> memref<64x96xf32, strided<[?, ?], offset: ?>>, sym_name = "matmul_tiled_transposed"}> ({
  ^bb0(%arg0: memref<128x64xf32, strided<[?, ?], offset: ?>> loc("lhs_At_128x64"), %arg1: memref<128x96xf32, strided<[?, ?], offset: ?>> loc("rhs_B_128x96"), %arg2: memref<64x96xf32, strided<[?, ?], offset: ?>> loc("out_C_64x96")):
    %0 = "arith.constant"() <{value = 0 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":22:10)
    %1 = "arith.constant"() <{value = 16 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":23:10)
    %2 = "arith.constant"() <{value = 24 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":24:10)
    %3 = "arith.constant"() <{value = 64 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":25:10)
    %4 = "arith.constant"() <{value = 96 : index}> : () -> index loc("kernel/matmul_tiled_transposed.mlir":26:10)
    %5 = "scf.for"(%0, %3, %1, %arg2) ({
    ^bb0(%arg3: index loc("tile.loop_m"), %arg4: memref<64x96xf32, strided<[?, ?], offset: ?>> loc("out_C_64x96")):
      %6 = "scf.for"(%0, %4, %2, %arg4) ({
      ^bb0(%arg5: index loc("tile.loop_n"), %arg6: memref<64x96xf32, strided<[?, ?], offset: ?>> loc("kernel/matmul_tiled_transposed.mlir":29:17)):
        %7 = "memref.subview"(%arg0, %arg3) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_offsets = array<i64: 0, -9223372036854775808>, static_sizes = array<i64: 128, 16>, static_strides = array<i64: 1, 1>}> : (memref<128x64xf32, strided<[?, ?], offset: ?>>, index) -> memref<128x16xf32, strided<[?, ?], offset: ?>> loc("tile.lhsT_128x16")
        %8 = "memref.subview"(%arg1, %arg5) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_offsets = array<i64: 0, -9223372036854775808>, static_sizes = array<i64: 128, 24>, static_strides = array<i64: 1, 1>}> : (memref<128x96xf32, strided<[?, ?], offset: ?>>, index) -> memref<128x24xf32, strided<[?, ?], offset: ?>> loc("tile.rhs_128x24")
        %9 = "memref.subview"(%arg6, %arg3, %arg5) <{operandSegmentSizes = array<i32: 1, 2, 0, 0>, static_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_sizes = array<i64: 16, 24>, static_strides = array<i64: 1, 1>}> : (memref<64x96xf32, strided<[?, ?], offset: ?>>, index, index) -> memref<16x24xf32, strided<[?, ?], offset: ?>> loc("tile.out_16x24")
        "linalg.matmul"(%7, %8, %9) <{indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], operandSegmentSizes = array<i32: 2, 1>}> ({
        ^bb0(%arg7: f32 loc(unknown), %arg8: f32 loc(unknown), %arg9: f32 loc(unknown)):
          %11 = "arith.mulf"(%arg7, %arg8) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc(unknown)
          %12 = "arith.addf"(%arg9, %11) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32 loc(unknown)
          "linalg.yield"(%12) : (f32) -> () loc(unknown)
        }) {operand_tags = ["tile.lhsT_128x16", "tile.rhs_128x24", "tile.out_16x24"]} : (memref<128x16xf32, strided<[?, ?], offset: ?>>, memref<128x24xf32, strided<[?, ?], offset: ?>>, memref<16x24xf32, strided<[?, ?], offset: ?>>) -> () loc("matmul_tiled_transposed.mm")
        %10 = "memref.subview"(%arg6, %arg3, %arg5) <{operandSegmentSizes = array<i32: 1, 2, 0, 0>, static_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_sizes = array<i64: 16, 24>, static_strides = array<i64: 1, 1>}> : (memref<64x96xf32, strided<[?, ?], offset: ?>>, index, index) -> memref<16x24xf32, strided<[?, ?], offset: ?>> loc("tile.insert_16x24")
        "memref.copy"(%9, %10) : (memref<16x24xf32, strided<[?, ?], offset: ?>>, memref<16x24xf32, strided<[?, ?], offset: ?>>) -> () loc("tile.insert_16x24")
        "scf.yield"(%arg6) : (memref<64x96xf32, strided<[?, ?], offset: ?>>) -> () loc("kernel/matmul_tiled_transposed.mlir":51:7)
      }) : (index, index, index, memref<64x96xf32, strided<[?, ?], offset: ?>>) -> memref<64x96xf32, strided<[?, ?], offset: ?>> loc("tile.loop_n")
      "scf.yield"(%6) : (memref<64x96xf32, strided<[?, ?], offset: ?>>) -> () loc("kernel/matmul_tiled_transposed.mlir":53:5)
    }) : (index, index, index, memref<64x96xf32, strided<[?, ?], offset: ?>>) -> memref<64x96xf32, strided<[?, ?], offset: ?>> loc("tile.loop_m")
    "func.return"(%5) : (memref<64x96xf32, strided<[?, ?], offset: ?>>) -> () loc("kernel/matmul_tiled_transposed.mlir":56:3)
  }) : () -> () loc("matmul_tiled_transposed")
}) : () -> () loc("kernel/matmul_tiled_transposed.mlir":0:0)
