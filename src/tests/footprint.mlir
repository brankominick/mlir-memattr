// Intermediate footprint
//
// RUN: attrib-opt %s --pass-pipeline="builtin.module(cse)" --attrib-probe=false -attrib-out=%t.jsonl -o /dev/null
// RUN: FileCheck --input-file=%t.jsonl %s
// CHECK: "metric_footprint":"intermediate_bytes = sum of static byte sizes
// CHECK: "before":{
// CHECK-SAME: "summary":{
// CHECK-SAME: "intermediate_bytes":4656,"intermediate_unsupported":1,"intermediates":[
// CHECK-SAME: {"bytes":512,"loc":"loc(\"chain.stage1\")","op":"linalg.generic","result":0}
// CHECK-SAME: {"bytes":512,"loc":"loc(\"fused.transpose_tile\")","op":"linalg.transpose","result":0}
// CHECK-SAME: {"bytes":32,"loc":"loc(\"fused_local.transpose_tile\")","op":"linalg.transpose","result":0}
// CHECK-SAME: {"bytes":1024,"loc":"loc(\"unfused.transpose\")","op":"linalg.transpose","result":0}
// CHECK-SAME: {"bytes":2048,"loc":"loc(\"view.producer\")","op":"linalg.copy","result":0}
// CHECK-SAME: {"bytes":400,"loc":"loc(\"pad.padded\")","op":"tensor.pad","result":0}
// CHECK-SAME: {"bytes":128,"loc":"loc(\"nontiled_for.loop\")","op":"scf.for","result":0}
// CHECK-SAME: {"bytes":null,"loc":"loc(\"dyn.producer\")","op":"linalg.copy","result":0}]
// CHECK-SAME: "max_intermediate_bytes":2048
// CHECK-SAME: "delta":{
// CHECK-SAME: "summary":{
// CHECK-SAME: "intermediate_bytes":0

#id = affine_map<(d0, d1) -> (d0, d1)>
#tr = affine_map<(d0, d1) -> (d1, d0)>

// producer -> consumer handoff
func.func @chain(%A: tensor<16x8xf32>, %B: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %e = tensor.empty() : tensor<8x16xf32>
  %t = linalg.generic {indexing_maps = [#tr, #id],
                       iterator_types = ["parallel", "parallel"]}
       ins(%A : tensor<16x8xf32>) outs(%e : tensor<8x16xf32>) {
  ^bb0(%a: f32, %o: f32):
    linalg.yield %a : f32
  } -> tensor<8x16xf32> loc("chain.stage1")
  %r = linalg.generic {indexing_maps = [#id, #id, #id],
                       iterator_types = ["parallel", "parallel"]}
       ins(%t, %B : tensor<8x16xf32>, tensor<8x16xf32>) outs(%B : tensor<8x16xf32>) {
  ^bb0(%x: f32, %b: f32, %o: f32):
    %s = arith.addf %x, %b : f32
    linalg.yield %s : f32
  } -> tensor<8x16xf32> loc("chain.stage2")
  return %r : tensor<8x16xf32>
}

// fill -> matmul outs(fill): destination-passing continuation, not counted.
func.func @fill_matmul(%A: tensor<4x2xf32>, %B: tensor<2x8xf32>) -> tensor<4x8xf32> {
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4x8xf32>
  %f = linalg.fill ins(%z : f32) outs(%e : tensor<4x8xf32>) -> tensor<4x8xf32> loc("fm.fill")
  %m = linalg.matmul ins(%A, %B : tensor<4x2xf32>, tensor<2x8xf32>)
                     outs(%f : tensor<4x8xf32>) -> tensor<4x8xf32> loc("fm.matmul")
  return %m : tensor<4x8xf32>
}

// fused order with hoisted tensor.empty: backing allocation is full 8x16xf32 (512 B)
func.func @fused(%A: tensor<16x8xf32>, %B: tensor<8x16xf32>,
                 %C: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %e = tensor.empty() : tensor<8x16xf32>
  %r = scf.forall (%i, %j) = (0, 0) to (8, 16) step (2, 4)
       shared_outs(%o = %C) -> (tensor<8x16xf32>) {
    %as = tensor.extract_slice %A[%j, %i] [4, 2] [1, 1] : tensor<16x8xf32> to tensor<4x2xf32>
    %es = tensor.extract_slice %e[%i, %j] [2, 4] [1, 1] : tensor<8x16xf32> to tensor<2x4xf32>
    %tt = linalg.transpose ins(%as : tensor<4x2xf32>) outs(%es : tensor<2x4xf32>)
          permutation = [1, 0] loc("fused.transpose_tile")
    %bs = tensor.extract_slice %B[%i, %j] [2, 4] [1, 1] : tensor<8x16xf32> to tensor<2x4xf32>
    %os = tensor.extract_slice %o[%i, %j] [2, 4] [1, 1] : tensor<8x16xf32> to tensor<2x4xf32>
    %add = linalg.add ins(%tt, %bs : tensor<2x4xf32>, tensor<2x4xf32>)
                      outs(%os : tensor<2x4xf32>) -> tensor<2x4xf32> loc("fused.add_tile")
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %add into %o[%i, %j] [2, 4] [1, 1]
          : tensor<2x4xf32> into tensor<8x16xf32>
    }
  }
  return %r : tensor<8x16xf32>
}

// fused order with loop-local tensor.empty: tile-sized 2x4xf32 (32 B)
func.func @fused_local(%A: tensor<16x8xf32>, %B: tensor<8x16xf32>,
                       %C: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %r = scf.forall (%i, %j) = (0, 0) to (8, 16) step (2, 4)
       shared_outs(%o = %C) -> (tensor<8x16xf32>) {
    %as = tensor.extract_slice %A[%j, %i] [4, 2] [1, 1] : tensor<16x8xf32> to tensor<4x2xf32>
    %es = tensor.empty() : tensor<2x4xf32>
    %tt = linalg.transpose ins(%as : tensor<4x2xf32>) outs(%es : tensor<2x4xf32>)
          permutation = [1, 0] loc("fused_local.transpose_tile")
    %bs = tensor.extract_slice %B[%i, %j] [2, 4] [1, 1] : tensor<8x16xf32> to tensor<2x4xf32>
    %os = tensor.extract_slice %o[%i, %j] [2, 4] [1, 1] : tensor<8x16xf32> to tensor<2x4xf32>
    %add = linalg.add ins(%tt, %bs : tensor<2x4xf32>, tensor<2x4xf32>)
                      outs(%os : tensor<2x4xf32>) -> tensor<2x4xf32> loc("fused_local.add_tile")
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %add into %o[%i, %j] [2, 4] [1, 1]
          : tensor<2x4xf32> into tensor<8x16xf32>
    }
  }
  return %r : tensor<8x16xf32>
}

// unfused order: the full transpose is outside the loop and read through
// extract_slice inside it -> counted at full size.
func.func @unfused(%A: tensor<16x16xf32>, %B: tensor<16x16xf32>,
                   %C: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %e = tensor.empty() : tensor<16x16xf32>
  %t = linalg.transpose ins(%A : tensor<16x16xf32>) outs(%e : tensor<16x16xf32>)
       permutation = [1, 0] loc("unfused.transpose")
  %r = scf.forall (%i, %j) = (0, 0) to (16, 16) step (4, 4)
       shared_outs(%o = %C) -> (tensor<16x16xf32>) {
    %ts = tensor.extract_slice %t[%i, %j] [4, 4] [1, 1] : tensor<16x16xf32> to tensor<4x4xf32>
    %bs = tensor.extract_slice %B[%i, %j] [4, 4] [1, 1] : tensor<16x16xf32> to tensor<4x4xf32>
    %os = tensor.extract_slice %o[%i, %j] [4, 4] [1, 1] : tensor<16x16xf32> to tensor<4x4xf32>
    %add = linalg.add ins(%ts, %bs : tensor<4x4xf32>, tensor<4x4xf32>)
                      outs(%os : tensor<4x4xf32>) -> tensor<4x4xf32> loc("unfused.add_tile")
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %add into %o[%i, %j] [4, 4] [1, 1]
          : tensor<4x4xf32> into tensor<16x16xf32>
    }
  }
  return %r : tensor<16x16xf32>
}

// tiled loop with insert_slice: the tile result is an output, not counted
func.func @insert_tile(%X: tensor<8x4xf32>, %Y: tensor<8x4xf32>,
                       %C: tensor<8x4xf32>) -> tensor<8x4xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %r = scf.for %i = %c0 to %c8 step %c4 iter_args(%acc = %C) -> (tensor<8x4xf32>) {
    %xs = tensor.extract_slice %X[%i, 0] [4, 4] [1, 1] : tensor<8x4xf32> to tensor<4x4xf32>
    %ys = tensor.extract_slice %Y[%i, 0] [4, 4] [1, 1] : tensor<8x4xf32> to tensor<4x4xf32>
    %as = tensor.extract_slice %acc[%i, 0] [4, 4] [1, 1] : tensor<8x4xf32> to tensor<4x4xf32>
    %t = linalg.add ins(%xs, %ys : tensor<4x4xf32>, tensor<4x4xf32>)
                    outs(%as : tensor<4x4xf32>) -> tensor<4x4xf32> loc("ins.add_tile")
    %u = tensor.insert_slice %t into %acc[%i, 0] [4, 4] [1, 1]
         : tensor<4x4xf32> into tensor<8x4xf32>
    scf.yield %u : tensor<8x4xf32>
  }
  return %r : tensor<8x4xf32>
}

// read through a view-like op: still a handoff, counted
func.func @view_follow(%X: tensor<8x8x8xf32>) -> tensor<64x8xf32> {
  %e = tensor.empty() : tensor<8x8x8xf32>
  %p = linalg.copy ins(%X : tensor<8x8x8xf32>) outs(%e : tensor<8x8x8xf32>)
       -> tensor<8x8x8xf32> loc("view.producer")
  %c = tensor.collapse_shape %p [[0, 1], [2]] : tensor<8x8x8xf32> into tensor<64x8xf32>
  %e2 = tensor.empty() : tensor<64x8xf32>
  %r = linalg.copy ins(%c : tensor<64x8xf32>) outs(%e2 : tensor<64x8xf32>)
       -> tensor<64x8xf32> loc("view.consumer")
  return %r : tensor<64x8xf32>
}

// tensor.pad intermediate read by a downstream op -> counted (10*10*4 = 400 B)
func.func @pad_intermediate(%A: tensor<8x8xf32>) -> tensor<10x10xf32> {
  %z = arith.constant 0.0 : f32
  %p = tensor.pad %A low[1, 1] high[1, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %z : f32
  } : tensor<8x8xf32> to tensor<10x10xf32> loc("pad.padded")
  %e = tensor.empty() : tensor<10x10xf32>
  %r = linalg.copy ins(%p : tensor<10x10xf32>) outs(%e : tensor<10x10xf32>)
       -> tensor<10x10xf32> loc("pad.consumer")
  return %r : tensor<10x10xf32>
}

// non-tiled scf.for producer loop initialized by tensor.empty -> counted (4*8*4 = 128 B)
func.func @nontiled_for(%A: tensor<4x8xf32>, %B: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %z = arith.constant 0.0 : f32
  %e0 = tensor.empty() : tensor<4x8xf32>
  %init = linalg.fill ins(%z : f32) outs(%e0 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %mid = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %init) -> (tensor<4x8xf32>) {
    %s = linalg.add ins(%A, %B : tensor<4x8xf32>, tensor<4x8xf32>) outs(%acc : tensor<4x8xf32>)
         -> tensor<4x8xf32>
    scf.yield %s : tensor<4x8xf32>
  } loc("nontiled_for.loop")
  %e1 = tensor.empty() : tensor<4x8xf32>
  %r = linalg.copy ins(%mid : tensor<4x8xf32>) outs(%e1 : tensor<4x8xf32>)
       -> tensor<4x8xf32> loc("nontiled_for.consumer")
  return %r : tensor<4x8xf32>
}

// non-static shape: counted as unsupported
func.func @dynamic(%X: tensor<?x4xf32>, %Y: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %p = linalg.copy ins(%X : tensor<?x4xf32>) outs(%Y : tensor<?x4xf32>)
       -> tensor<?x4xf32> loc("dyn.producer")
  %r = linalg.copy ins(%p : tensor<?x4xf32>) outs(%X : tensor<?x4xf32>)
       -> tensor<?x4xf32> loc("dyn.consumer")
  return %r : tensor<?x4xf32>
}
