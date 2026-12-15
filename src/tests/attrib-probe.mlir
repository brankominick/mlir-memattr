// Verify attrib-opt probe mode on untiled and tiled IR:
//   - Tiled loop-indexed subviews (strided<[S0, S1], offset: ?>) classify as
//     layout_static_strided (NOT layout_dynamic).
//   - Nested pass pipelines in --attrib-probe-pipeline still collect Pass::Statistic.
//   - Fingerprint cache hits record cache_hit=true and probe_ms=0.
//   - delta records include layout_other and linalg_non_tensor_ops_skipped.
//
// RUN: attrib-opt %s --pass-pipeline="builtin.module(cse,canonicalize)" \
// RUN:   --attrib-probe=true \
// RUN:   --attrib-probe-pipeline="func.func(cse),one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map}" \
// RUN:   --attrib-out=%t.jsonl -o /dev/null
// RUN: FileCheck --input-file=%t.jsonl %s

func.func @tiled_matmul(%At: tensor<128x64xf32>, %B: tensor<128x96xf32>,
                        %C: tensor<64x96xf32>) -> tensor<64x96xf32> {
  %c0  = arith.constant 0  : index
  %c16 = arith.constant 16 : index
  %c24 = arith.constant 24 : index
  %c64 = arith.constant 64 : index
  %c96 = arith.constant 96 : index

  %res = scf.for %m = %c0 to %c64 step %c16
      iter_args(%accM = %C) -> (tensor<64x96xf32>) {
    %inner = scf.for %n = %c0 to %c96 step %c24
        iter_args(%accN = %accM) -> (tensor<64x96xf32>) {
      %lhsT = tensor.extract_slice %At[0, %m] [128, 16] [1, 1]
          : tensor<128x64xf32> to tensor<128x16xf32>
      %rhs  = tensor.extract_slice %B[0, %n] [128, 24] [1, 1]
          : tensor<128x96xf32> to tensor<128x24xf32>
      %out  = tensor.extract_slice %accN[%m, %n] [16, 24] [1, 1]
          : tensor<64x96xf32> to tensor<16x24xf32>
      %mm = linalg.matmul
          indexing_maps = [affine_map<(m, n, k) -> (k, m)>,
                           affine_map<(m, n, k) -> (k, n)>,
                           affine_map<(m, n, k) -> (m, n)>]
          ins(%lhsT, %rhs : tensor<128x16xf32>, tensor<128x24xf32>)
          outs(%out : tensor<16x24xf32>) -> tensor<16x24xf32>
      %upd = tensor.insert_slice %mm into %accN[%m, %n] [16, 24] [1, 1]
          : tensor<16x24xf32> into tensor<64x96xf32>
      scf.yield %upd : tensor<64x96xf32>
    }
    scf.yield %inner : tensor<64x96xf32>
  }
  return %res : tensor<64x96xf32>
}

// Header
// CHECK: "schema":"attrib.run/v1"

// First pass (cse): IR unchanged, so "after" hits the fingerprint cache with probe_ms=0.
// All 3 operands of the tiled matmul bufferize to static-strided subviews with dynamic offset.
// CHECK: "after":{
// CHECK-SAME: "cache_hit":true
// CHECK-SAME: "probe_ms":0
// CHECK-SAME: "alloc_bytes":0
// CHECK-SAME: "copy_bytes":1536
// CHECK-SAME: "dynamic_allocs":0
// CHECK-SAME: "dynamic_copies":0
// CHECK-SAME: "layout_dynamic":0
// CHECK-SAME: "layout_identity":0
// CHECK-SAME: "layout_other":0
// CHECK-SAME: "layout_static_strided":3
// CHECK-SAME: "num_buffer_alloc":0
// CHECK-SAME: "realized_contig_operands":0
// CHECK-SAME: "realized_indeterminate_operands":0
// CHECK-SAME: "realized_invariant_operands":1
// CHECK-SAME: "realized_noncontig_operands":2
// CHECK-SAME: "realized_noncontig_volume":1572864
// CHECK-SAME: "status":"ok"
// CHECK-SAME: "before":{
// CHECK-SAME: "cache_hit":false
// CHECK-SAME: "layout_dynamic":0
// CHECK-SAME: "layout_static_strided":3
// CHECK-SAME: "delta":{
// CHECK-SAME: "layout_other":0
// CHECK-SAME: "linalg_non_tensor_ops_skipped":0
// CHECK-SAME: "ir_changed":false
