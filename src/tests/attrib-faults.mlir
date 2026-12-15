// Verify attrib-opt fault-injection modes used as negative controls:
//   - no-adaptor-filter: emits OpToOpPassAdaptor records
//   - weight-no-loops:   omits enclosing loop trip counts from weight
//   - mutate:            injects attrib.fault attribute into module IR
//   - probe-original:    mutates live module IR via probe pipeline
//   - drop-record:       drops first non-zero delta pass record
//
// RUN: attrib-opt %s --pass-pipeline="builtin.module(func.func(cse))" --attrib-probe=false --attrib-fault=no-adaptor-filter --attrib-out=%t.adaptor.jsonl -o /dev/null
// RUN: FileCheck --check-prefix=ADAPTOR --input-file=%t.adaptor.jsonl %s
//
// RUN: attrib-opt %s --pass-pipeline="builtin.module(cse)" --attrib-probe=false --attrib-fault=weight-no-loops --attrib-out=%t.noloops.jsonl -o /dev/null
// RUN: FileCheck --check-prefix=NOLOOPS --input-file=%t.noloops.jsonl %s
//
// RUN: attrib-opt %s --pass-pipeline="builtin.module(cse)" --attrib-probe=false --attrib-fault=mutate --attrib-out=%t.mutate.jsonl -o %t.mutate.mlir
// RUN: FileCheck --check-prefix=MUTATE --input-file=%t.mutate.mlir %s
//
// RUN: attrib-opt %s --pass-pipeline="builtin.module(cse)" --attrib-probe=true \
// RUN:   --attrib-probe-pipeline="one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map}" \
// RUN:   --attrib-fault=probe-original --attrib-out=%t.probeorig.jsonl -o %t.probeorig.mlir
// RUN: FileCheck --check-prefix=PROBEORIG --input-file=%t.probeorig.mlir %s
//
// RUN: attrib-opt %s --pass-pipeline="builtin.module(one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map})" \
// RUN:   --attrib-probe=false --attrib-fault=drop-record --attrib-out=%t.drop.jsonl -o /dev/null
// RUN: FileCheck --check-prefix=DROP --input-file=%t.drop.jsonl %s

func.func @loop_transpose(%A: tensor<16x8xf32>, %C: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %r = scf.for %i = %c0 to %c8 step %c4 iter_args(%acc = %C) -> (tensor<8x16xf32>) {
    %as = tensor.extract_slice %A[0, %i] [16, 4] [1, 1] : tensor<16x8xf32> to tensor<16x4xf32>
    %os = tensor.extract_slice %acc[%i, 0] [4, 16] [1, 1] : tensor<8x16xf32> to tensor<4x16xf32>
    %t = linalg.transpose ins(%as : tensor<16x4xf32>) outs(%os : tensor<4x16xf32>) permutation = [1, 0]
    %u = tensor.insert_slice %t into %acc[%i, 0] [4, 16] [1, 1] : tensor<4x16xf32> into tensor<8x16xf32>
    scf.yield %u : tensor<8x16xf32>
  }
  return %r : tensor<8x16xf32>
}

// ADAPTOR: mlir::detail::OpToOpPassAdaptor

// Without loop weight, 4x16 tile has weight 64 instead of 128 (2 * 64).
// NOLOOPS: "noncontig_volume":64

// MUTATE: attrib.fault

// probe-original leaks bufferized memref IR into the main output.
// PROBEORIG: memref<16x8xf32>

// drop-record emits the header and drops the single non-zero bufferization record.
// DROP: "schema":"attrib.run/v1"
// DROP-NOT: "status":"ok"
