// Comparing against the round-trip rather than against the source file isolates
// "did the pass change anything" from "did the printer normalize anything".
//
// RUN: prediction-opt %s -o %t.roundtrip.mlir
// RUN: prediction-opt %s -contiguity-snapshot="snapshot-file=%t.json" -o %t.analyzed.mlir
// RUN: diff %t.roundtrip.mlir %t.analyzed.mlir
//
// no verdict may leak into the IR as an attribute.
// RUN: FileCheck --input-file=%t.analyzed.mlir %s
// CHECK-NOT: contiguous
// CHECK-NOT: prediction_verdict

func.func @plain(%A: tensor<64x128xf32>, %B: tensor<128x96xf32>,
                 %C: tensor<64x96xf32>) -> tensor<64x96xf32> {
  %0 = linalg.matmul
      ins(%A, %B : tensor<64x128xf32>, tensor<128x96xf32>)
      outs(%C : tensor<64x96xf32>) -> tensor<64x96xf32>
  return %0 : tensor<64x96xf32>
}
