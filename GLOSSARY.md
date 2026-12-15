# Glossary of Terms

Definitions for terms and schema concepts used across `mlir-memattr` (and cross-referenced by its companion experiment repository `mlir-memory-experiments`).

## Core `mlir-memattr` Vocabulary

| Term | Meaning |
|---|---|
| **Assumed layout (`assumed_layout`)** | Pre-bufferization layout assumption (`row-major-identity`, denoted $L_0$ in prose) applied when only Linalg-on-tensors shapes and indexing maps exist. Verdicts are conditional on the bufferizer realizing this layout. |
| **Prediction** | Static per-operand contiguity verdict computed from `assumed_layout ∘ indexing_map` (and optionally `tensor.extract_slice` geometry) before bufferization, emitted by `prediction-opt` (`prediction.snapshot/v1`, `prediction.snapshot/v2`). |
| **`follow-slice-chain`** | Analysis option composing enclosing `tensor.extract_slice` / `tensor.cast` (and loop-carried `iter_arg` / `shared_outs`) strides from the root tensor rather than assuming dense strides over the tile's own shape. |
| **Verdict** | Per-operand static classification from the innermost iteration dimension's composed stride coefficient: `contiguous` (`1`), `invariant` (`0`), `non-contiguous` (other static value), `scalar` (non-shaped register operand), or `unsupported-{map,dynamic-shape,slice-chain}`. |
| **Outcome** | What upstream MLIR `one-shot-bufferize` actually realizes for the exact same frozen IR. |
| **Analysis-only outcome** | Outcome run with `test-analysis-only`; records in-place decisions (`__inplace_operands_attr__`) without rewriting tensors to memrefs. |
| **Full outcome** | Outcome run that fully rewrites tensors to memrefs and emits allocation/in-place/out-of-place `Pass::Statistic` counts. |
| **Outcome pipeline** | Pass pipeline and option strings generated exclusively from [pipeline/options.yaml](pipeline/options.yaml) by [pipeline/optgen.py](pipeline/optgen.py). |
| **Layout preset (`layout`)** | Named set of `one-shot-bufferize` layout-map options under `layouts:` in `pipeline/options.yaml`. `default` uses LLVM's pin defaults (dynamic function-boundary layouts); `identity` forces `identity-layout-map`. |
| **Frozen IR** | Canonicalized generic-form IR (`canonicalize,cse`, `--mlir-print-op-generic --mlir-print-debuginfo --mlir-print-local-scope`) shared identically as read-only input by prediction and outcome runs. |
| **Realized contiguity** | Post-bufferization contiguity evaluator (`validation/harness/linkage.py`) composing each realized `MemRefType`'s actual strides with the op's `indexing_map`. |
| **Linkage** | Operand-identity join pairing each `prediction-opt` operand record with its `analysis-only` and `full` outcome operands (`validation/harness/join.py`, `linkage.py`). |
| **Contiguity scoring (`scoring_status`)** | Whether a joined operand's prediction can be scored against realized contiguity (`scored` vs. `not-scored`). |
| **Non-contiguity resolution (`resolution`)** | Post-bufferization disposition of an operand predicted `non-contiguous`: `map-carried`, `inserted-copy`, `folded-away`, `indeterminate`, or `model-error`. |
| **`layout_informative`** | Boolean flag in linkage records marking whether a scored verdict actually tested memref layout (`false` when an invariant map produces `0 * ? = 0` under dynamic strides). |
| **Negative control** | Paired fault-injected check (`validation/harness/checks.py`, `--attrib-fault` in `attrib-opt`) verifying that each invariant check fails when its condition is deliberately violated. |
| **`noncontig_volume`** | Module-wide static summary metric in `attrib-opt`: sum over `linalg-on-tensors` ops of `weight(op) * (# non-contiguous operands)`, where `weight(op)` is static iteration volume times enclosing loop trip counts. |
| **`intermediate_bytes`** | Unweighted cumulative static byte footprint of materialized intermediate tensor handoffs (from `linalg-on-tensors`, `linalg.pack`/`unpack`, and internally initialized tiled producer loops) read by downstream consumers. |
| **SODA baseline** | Op-count intensity metric from Agostini et al. (ICCAD 2022, §3.1): `innermost_arith_ops * product(loop_extents)` (op-local in `prediction-opt`; enclosing-loop weighted as `soda_total` in `attrib-opt`), with no memory term. |
| **Probe pipeline (`--attrib-probe-pipeline`)** | Module-level outcome pipeline (e.g., `one-shot-bufferize{...}`) run by `attrib-opt` on a fresh clone of the top-level module at each IR-changing pass boundary. |
| **Instrument validation** | Automated check suite (`validation/harness/run.py`) verifying `prediction-opt` against hand-derived expectations and against `one-shot-bufferize` outcomes on hand-written kernels. |

## Companion Experiment Terms (`mlir-memory-experiments`)

| Term | Meaning |
|---|---|
| **Per-pass attribution** | Experiment running `attrib-opt` across pass pipelines to attribute static and bufferization-probe deltas to individual passes. |
| **Hardware anchoring** | Experiment testing whether per-pass attribution deltas predict measured hardware runtime and L1D load misses. |
| **LLVM pipeline (`llvm_pipeline`)** | Anchoring's backend compilation configuration (`opt -passes=` + `llc` flags): `primary` (registered order-preserving scalar arm) vs. `secondary` (`default<O3>`). |
| **Measurement** | Hardware timer and PMU counter readings collected by `anchor-bench` in `mlir-memory-experiments`. |
