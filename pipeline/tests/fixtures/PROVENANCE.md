# Fixture provenance

Fixtures for `../test_pass_statistics.py`. `stats-kernel.mlir` is hand-written. The two `.txt` files are captured `mlir-opt` stderr outputs.

| Fixture | Content |
|---|---|
| `stats-kernel.mlir` | Input kernel (header comment notes which op feeds which counter). |
| `stats-list.txt` | stderr with `-mlir-pass-statistics-display=list` (expected format). |
| `stats-pipeline.txt` | stderr with `-mlir-pass-statistics-display=pipeline` (rejected by parser). |

## Capture (2026-12-02T13:41:52Z)

Captured using `toolpaths.resolve("mlir-opt")` at LLVM pin `4434dabb69916856b824f68a64b029c67175e532`:
- path: `$LLVM_BUILD/bin/mlir-opt`
- sha256: `713a03e06f1ec69de99ff32ace94c50fe2161c3cd1c88e3d613e0de25d5d09fd`

```sh
mlir_opt=$(.venv/bin/python -c 'import toolpaths; print(toolpaths.resolve("mlir-opt").path)')
spec=$(.venv/bin/python -c 'from pipeline import optgen; print(optgen.pass_spec(optgen.load(), "default"))')
for mode in list pipeline; do
  "$mlir_opt" pipeline/tests/fixtures/stats-kernel.mlir \
    --pass-pipeline="builtin.module(cse,$spec)" \
    -mlir-pass-statistics -mlir-pass-statistics-display="$mode" \
    -o /dev/null 2> "pipeline/tests/fixtures/stats-$mode.txt"
done
```

Notes on the captured counts:
- `spec` resolved to `one-shot-bufferize{bufferize-function-boundaries}` (`default` layout, full run).
- `num-cse'd` is 4 while CSE erases 2 duplicate ops (`%c0_again`, `%zero_again`): at this LLVM pin, CSE increments the counter in both `replaceUsesAndDelete` (`mlir/lib/Transforms/CSE.cpp:174`) and its pure-op call site (`:271`). `num-dce'd` is 1 (`%unused`).
- `OneShotBufferizePass`: `num-buffer-alloc` = 2 (`%empty` + copy for out-of-place insert into `%a`, `Bufferize.cpp:229-232`); `num-tensor-in-place` = 6 (`OneShotAnalysis.cpp:163-177`); `num-tensor-out-of-place` = 1.

## sha256

Verify from this directory with `shasum -a 256 -c`:

```
e383d246a76db0f809b41a1522d106edc0801ab6d0d2c7e40b09cb6d79276021  stats-kernel.mlir
de03b886da77626e74de4249992939e7152773146e7284456e5d3a99cbaf6ad7  stats-list.txt
489bc001fced97ae3de5421d6461dbfa597bc052e6830e0d991a9c0dea456d71  stats-pipeline.txt
```
