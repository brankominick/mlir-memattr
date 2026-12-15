# mlir-memattr

Standalone MLIR memory-attribution compiler instrument, outcome pipeline specification, and instrument validation suite.

## Components

- `src/`: Out-of-tree MLIR C++17 tools built against pinned LLVM/MLIR `llvmorg-22.1.0` (`4434dabb69916856b824f68a64b029c67175e532`):
  - **`prediction-opt`**: Read-only static per-operand contiguity analyzer (`prediction.snapshot/v1`, `prediction.snapshot/v2`). Does not link `MLIRRegisterAllPasses` and refuses any bufferization pass or option flag in `argv`.
  - **`attrib-opt`**: Per-pass memory attribution observer (`attrib.run/v1`) combining static `ModuleSummary` metrics (`noncontig_volume`, `intermediate_bytes`, `soda_total`) with a cloned-module outcome-pipeline probe supplied via `--attrib-probe-pipeline`.
  - **`src/tests/`**: Lit / FileCheck suite (`check-instrument`) covering `prediction-opt`, `attrib-opt` probe mode, fault-injection controls, and edge-case regressions.
- `pipeline/`: Single-source outcome pipeline specification (`options.yaml`), option/pass-spec generator (`optgen.py`), and strict `mlir-opt -mlir-pass-statistics` list-mode parser (`pass_statistics.py`). Packaged via `pyproject.toml` so downstream repositories can install it cleanly (`pip install -e ./deps/mlir-memattr`) without importing `validation/`.
- `validation/`: Hand-derived validation kernels (`validation/kernels/`) and end-to-end validation harness (`python -m validation.harness.run`) running 16 checks and 16 paired negative controls.
- `toolpaths.py`: Single path, SHA-256, LLVM pin (`VCSRevision.h`), and git provenance resolver for this repository.
- `GLOSSARY.md`: Naming, metric, and schema vocabulary.

## Prerequisites: Pinned LLVM/MLIR Build

`mlir-memattr` requires LLVM/MLIR built at commit `4434dabb69916856b824f68a64b029c67175e532` (`llvmorg-22.1.0`) with assertions enabled (`LLVM_ENABLE_ASSERTIONS=ON` is enforced at CMake configure time):

```bash
git clone https://github.com/llvm/llvm-project.git
git -C llvm-project checkout 4434dabb69916856b824f68a64b029c67175e532
cmake -G Ninja -S llvm-project/llvm -B llvm-project/build \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_TARGETS_TO_BUILD=host \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON
ninja -C llvm-project/build mlir-opt mlir-translate opt llc FileCheck
```

Environment variables honored by `toolpaths.py`:
- `LLVM_BUILD` (default: `$HOME/dev/llvm-project/build`)
- `INSTRUMENT_BUILD` (default: `<repo-root>/build`)

## Build and Test

```bash
# 1. Configure and build against pinned LLVM/MLIR
LLVM_BUILD="${LLVM_BUILD:-$HOME/dev/llvm-project/build}"
cmake -G Ninja -S src -B build \
  -DMLIR_DIR="$LLVM_BUILD/lib/cmake/mlir" \
  -DLLVM_DIR="$LLVM_BUILD/lib/cmake/llvm" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C build
ninja -C build check-instrument

# 2. Create Python 3.11+ venv and install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 3. Verify toolpaths and run Python unit tests
.venv/bin/python -m toolpaths
.venv/bin/python -m unittest discover -s pipeline/tests -t .
.venv/bin/python -m unittest discover -s validation/harness/tests -t .

# 4. Run full instrument validation batch (requires clean git tree, or pass --allow-dirty for dev)
.venv/bin/python -m validation.harness.run
```

## `attrib-opt` Usage & Schema (`attrib.run/v1`)

```bash
./build/bin/attrib-opt kernel.mlir \
  --pass-pipeline="builtin.module(canonicalize,cse)" \
  --attrib-out=records.jsonl \
  --attrib-probe=true \
  --attrib-probe-pipeline="$(.venv/bin/python -c 'from pipeline import optgen; print(optgen.pass_spec(optgen.load(), "identity"))')" \
  -o /dev/null
```

Key flags:
- `--attrib-out=<file.jsonl>` (required): Output JSONL stream. Line 1 is the header (`schema: "attrib.run/v1"`, LLVM version, probe config, metric definitions); subsequent lines record each non-adaptor pass boundary (`before`, `after`, `ir_changed`, `delta.summary`, `delta.probe_result`).
- `--attrib-probe=true|false` (default: `true`): Enable/disable the cloned-module outcome probe.
- `--attrib-probe-pipeline=<pipeline>`: Module-level pipeline executed on a clone at each IR-changing pass boundary (cached by `OperationFingerPrint`; cache hits report `probe_ms: 0`).
- `--attrib-follow-slice-chain=true|false` (default: `true`): Controls whether the static `ModuleSummary` follows `tensor.extract_slice` chains.

## Scope & Modeling Assumptions

- **Conditional assumed-layout verdicts**: Static contiguity is computed under `assumed_layout = row-major-identity` (and in-place subview realization when `follow-slice-chain=true`). Verdicts are conditional on the bufferizer choosing those layouts; out-of-place copies or non-identity layouts are detected by the bufferization probe and realized-contiguity validation.
- **Innermost-dim execution order**: Assumes Linalg's last iterator dimension executes innermost. Downstream loop interchange, innermost tiling, or vectorization changes the realized execution order unless explicitly controlled.
- **Dialect-exit cliff**: `ModuleSummary` accounts `linalg-on-tensors` ops (and `linalg.pack`/`unpack` + internally initialized tiled producer loops), and the probe classifies `MemRefType` layouts on `linalg::LinalgOp`. Any pass lowering `linalg` to `scf`/`vector` or bufferizing tensors to `memref` causes `noncontig_volume` to drop to `0`; downstream analysis must check `linalg_tensor_ops` and `linalg_non_tensor_ops_skipped` before interpreting a drop to `0` as eliminated non-contiguity.
- **Intermediate footprint**: `intermediate_bytes` is the cumulative static byte sum of materialized intermediate handoffs (not peak live memory after buffer reuse).

## Authorship & Tooling Disclosure

This instrument and validation suite were designed, implemented, and verified by Brian Kominick while enrolled in an M.S. program at West Chester University. Large language model (LLM) coding assistants were used during development to assist with implementation and debugging, terminology and code refactoring, lit/unit test validation, documentation review, and peer-review-style critique. All architecture, modeling assumptions, analysis rules, validation criteria, and conclusions remain the author's own work and responsibility.