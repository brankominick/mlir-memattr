# Harness test fixtures

`out-of-place.mlir` is a small test fixture whose op output is also returned directly after the op writes it, forcing One-Shot Bufferize to allocate a new buffer. This exercises the harness's out-of-place buffer-root path on real MLIR output.

Captured 2026-12-02 (snapshot regenerated 2026-12-14) with tools from `toolpaths.resolve`:

| Tool | Path | sha256 |
|---|---|---|
| `mlir-opt` | `$LLVM_BUILD/bin/mlir-opt` (pin `4434dab`) | `713a03e06f1ec69de99ff32ace94c50fe2161c3cd1c88e3d613e0de25d5d09fd` |
| `prediction-opt` | `build/bin/prediction-opt` | `fdc94f866a24e1dcfe5f9a4ccc125d4c16a936afa9ed24ab9df185590386c6bf` |

```sh
mlir-opt out-of-place.mlir --mlir-print-op-generic --mlir-print-debuginfo --mlir-print-local-scope -o out-of-place.frozen.mlir
prediction-opt out-of-place.frozen.mlir '-contiguity-snapshot=snapshot-file=out-of-place.snapshot.json' --mlir-print-op-generic --mlir-print-debuginfo --mlir-print-local-scope -o /dev/null
mlir-opt out-of-place.frozen.mlir '--pass-pipeline=builtin.module(one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map unknown-type-conversion=identity-layout-map test-analysis-only})' --mlir-print-op-generic --mlir-print-debuginfo --mlir-print-local-scope -o out-of-place.analysis-only.mlir
mlir-opt out-of-place.frozen.mlir '--pass-pipeline=builtin.module(one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map unknown-type-conversion=identity-layout-map})' --mlir-print-op-generic --mlir-print-debuginfo --mlir-print-local-scope -o out-of-place.full.mlir
```

Option strings come from `pipeline.optgen` for the `identity` layout preset. In the capture, analysis-only marks the op `__inplace_operands_attr__ = ["true", "false"]`, full allocates a `memref<8x4xf32>` and copies `%arg1` into it, and the snapshot predicts operand 1 non-contiguous with innermost coefficient 4.

## sha256

```
85a8c5426ad626ca7ebf3eb5fe2abf7d0037bc874db97fdd2c1148be0d1340ef  out-of-place.mlir
842c64b723137dda203c7cbabf3be007770b270a87b529c636f0dbf04bff581d  out-of-place.frozen.mlir
32e110cbbc7e05024c2df875af0fbee9a784ddf4e43fb103d03f8fa226aae705  out-of-place.snapshot.json
6aa75407f6be646392af422b80e7d944456ddfd0f8ad2ad41c665b545d8e2c12  out-of-place.analysis-only.mlir
d4fe605ac62ee26fd48e29f4454a4b06a7839047f04df29c11a6cb3f2ff30a7f  out-of-place.full.mlir
```
