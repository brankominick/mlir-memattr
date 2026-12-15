// RUN: not prediction-opt %s -one-shot-bufferize 2>&1 | FileCheck %s
// RUN: not prediction-opt %s -pass-pipeline="builtin.module(one-shot-bufferize)" 2>&1 | FileCheck %s
// CHECK: cannot run when an argument
// CHECK: never share pass with

func.func @noop(%C: tensor<64x96xf32>) -> tensor<64x96xf32> {
  return %C : tensor<64x96xf32>
}
