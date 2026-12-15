// Edge-case soundness regressions for prediction-opt and attrib-opt:
//   1. UnrankedTensorType does not crash (unsupported-dynamic-shape)
//   2. Nested scf.for carrying an already-sliced tensor preserves parent stride
//   3. Scalar operand (linalg.fill) classifies as "scalar" (not unsupported_operands)
//   4. Bufferized memref LinalgOp is skipped by prediction-opt
//   5. Metadata-only tensor.dim read does not count as intermediate_bytes
//   6. scf.if yielded intermediate is counted in intermediate_bytes
//   7. Tiled producer loop -> consumer loop handoff is counted in intermediate_bytes
//   8. prediction-opt allows filesystem paths containing "bufferiz"
//
// RUN: mkdir -p %t.bufferize_path_ok
// RUN: cp %s %t.bufferize_path_ok/kernel.mlir
// RUN: prediction-opt %t.bufferize_path_ok/kernel.mlir -contiguity-snapshot="snapshot-file=%t.bufferize_path_ok/snap.json follow-slice-chain=true" -o /dev/null
// RUN: FileCheck --check-prefix=PRED --input-file=%t.bufferize_path_ok/snap.json %s
//
// RUN: attrib-opt %s --pass-pipeline="builtin.module(cse)" --attrib-probe=false --attrib-out=%t.attrib.jsonl -o /dev/null
// RUN: FileCheck --check-prefix=ATTRIB --input-file=%t.attrib.jsonl %s

// 1. Unranked tensor operand (via tensor.cast into linalg.generic)
func.func @unranked_safe(%u: tensor<*xf32>, %out: tensor<8xf32>) -> tensor<8xf32> {
  %r = tensor.cast %u : tensor<*xf32> to tensor<8xf32>
  %0 = linalg.copy ins(%r : tensor<8xf32>) outs(%out : tensor<8xf32>) -> tensor<8xf32> loc("unranked.copy")
  return %0 : tensor<8xf32>
}

// 2. Outer slice carried as inner scf.for iter_arg -> preserves root stride 64 (not dense 32)
func.func @sliced_iter_arg(%A: tensor<128x64xf32>) -> tensor<128x32xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %s1 = tensor.extract_slice %A[0, 0] [128, 32] [1, 1] : tensor<128x64xf32> to tensor<128x32xf32>
  %res = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %s1) -> (tensor<128x32xf32>) {
    %tile = tensor.extract_slice %acc[0, 0] [64, 16] [1, 1] : tensor<128x32xf32> to tensor<64x16xf32>
    %e = tensor.empty() : tensor<16x64xf32>
    %t = linalg.transpose ins(%tile : tensor<64x16xf32>) outs(%e : tensor<16x64xf32>)
         permutation = [1, 0] loc("sliced_iter.tr")
    scf.yield %acc : tensor<128x32xf32>
  }
  return %res : tensor<128x32xf32>
}

// 3. Scalar operand in linalg.fill -> verdict "scalar", 0 unsupported_operands
func.func @fill_scalar(%out: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %z = arith.constant 0.0 : f32
  %f = linalg.fill ins(%z : f32) outs(%out : tensor<4x8xf32>) -> tensor<4x8xf32> loc("fill.scalar")
  return %f : tensor<4x8xf32>
}

// 4. Bufferized memref LinalgOp -> skipped by prediction-opt
func.func @memref_op(%A: memref<4x4xf32>, %B: memref<4x4xf32>) {
  linalg.copy ins(%A : memref<4x4xf32>) outs(%B : memref<4x4xf32>) loc("memref.skipped")
  return
}

// 5. Metadata-only tensor.dim read -> NOT an intermediate (0 bytes)
func.func @dim_only(%A: tensor<8x8xf32>) -> (tensor<8x8xf32>, index) {
  %e = tensor.empty() : tensor<8x8xf32>
  %p = linalg.copy ins(%A : tensor<8x8xf32>) outs(%e : tensor<8x8xf32>) -> tensor<8x8xf32> loc("dim.producer")
  %c0 = arith.constant 0 : index
  %d = tensor.dim %p, %c0 : tensor<8x8xf32>
  return %p, %d : tensor<8x8xf32>, index
}

// 6. scf.if yielded intermediate -> counted (4*8*4 = 128 bytes)
func.func @if_yield(%cond: i1, %A: tensor<4x8xf32>, %B: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %t = scf.if %cond -> (tensor<4x8xf32>) {
    %e = tensor.empty() : tensor<4x8xf32>
    %c = linalg.copy ins(%A : tensor<4x8xf32>) outs(%e : tensor<4x8xf32>) -> tensor<4x8xf32> loc("if.then_prod")
    scf.yield %c : tensor<4x8xf32>
  } else {
    scf.yield %B : tensor<4x8xf32>
  }
  %e2 = tensor.empty() : tensor<4x8xf32>
  %r = linalg.add ins(%t, %B : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e2 : tensor<4x8xf32>) -> tensor<4x8xf32> loc("if.consumer")
  return %r : tensor<4x8xf32>
}

// 7. Tiled producer loop into tensor.empty -> read by consumer -> counted (8*8*4 = 256 bytes)
func.func @tiled_prod_cons(%A: tensor<8x8xf32>, %B: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %e = tensor.empty() : tensor<8x8xf32>
  %mid = scf.for %i = %c0 to %c8 step %c4 iter_args(%acc = %e) -> (tensor<8x8xf32>) {
    %as = tensor.extract_slice %A[%i, 0] [4, 8] [1, 1] : tensor<8x8xf32> to tensor<4x8xf32>
    %os = tensor.extract_slice %acc[%i, 0] [4, 8] [1, 1] : tensor<8x8xf32> to tensor<4x8xf32>
    %c = linalg.copy ins(%as : tensor<4x8xf32>) outs(%os : tensor<4x8xf32>) -> tensor<4x8xf32> loc("tiled.tile_copy")
    %u = tensor.insert_slice %c into %acc[%i, 0] [4, 8] [1, 1] : tensor<4x8xf32> into tensor<8x8xf32>
    scf.yield %u : tensor<8x8xf32>
  } loc("tiled.prod_loop")
  %e2 = tensor.empty() : tensor<8x8xf32>
  %r = linalg.add ins(%mid, %B : tensor<8x8xf32>, tensor<8x8xf32>) outs(%e2 : tensor<8x8xf32>) -> tensor<8x8xf32> loc("tiled.consumer")
  return %r : tensor<8x8xf32>
}

// PRED-LABEL: "loc": "loc(\"unranked.copy\")"
// PRED:       "verdict": "unsupported-dynamic-shape"

// PRED-LABEL: "loc": "loc(\"sliced_iter.tr\")"
// PRED:       "chain_depth": 2
// PRED:       "innermost_coeff": 64
// PRED:       "verdict": "non-contiguous"

// PRED-LABEL: "loc": "loc(\"fill.scalar\")"
// PRED:       "verdict": "scalar"

// PRED-NOT:   "memref.skipped"

// ATTRIB: "before":{
// ATTRIB-SAME: "intermediate_bytes":384
// ATTRIB-SAME: {"bytes":128,"loc":"loc(\"if.then_prod\")","op":"linalg.copy","result":0}
// ATTRIB-SAME: {"bytes":256,"loc":"loc(\"tiled.prod_loop\")","op":"scf.for","result":0}
// ATTRIB-SAME: "linalg_non_tensor_ops_skipped":1
// ATTRIB-SAME: "max_intermediate_bytes":256
// ATTRIB-SAME: "unsupported_operands":1
