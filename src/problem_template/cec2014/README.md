# CEC2014 benchmark assets

The native library, its C source, and all 360 input files were copied byte for
byte from `EAO/cec14_benchmark`. `assets_manifest.json` records the source,
size and SHA256 of every copied file. The DLL SHA256 is
`f0ea775dfa9f2c2d6494c00e49d2f2111d99c5b5891ffd3325955e8ba49da41e`.

This is the original project's Windows x64 evaluator. It requires 64-bit
Python on Windows and does not need an additional Python package or compiler.
The C source is retained for provenance, not compiled automatically.

Use `from src.problem_template.benchmark import cec14_benchmark`, then
`cec14_benchmark(10, 1).test([0.0] * 10)`. Results default to
`f(x) - 100 * function_id`, as in the old validation scripts. Pass
`subtract_bias=False` for raw objectives. The wrapper resolves the DLL and
input data relative to its own module, independent of the caller's cwd.

Supported dimensions are 2, 10, 20, 30, 50 and 100; F17..F22 and F29..F30
are undefined at dimension 2. All benchmark search bounds are [-100, 100].

The original DLL holds global working buffers and opens relative data paths
when the function/dimension changes. The wrapper serializes native calls and
briefly changes cwd only for that initialization, always restoring it. Use
separate processes for concurrent benchmark runs. Benchmark instances contain
no native handles and can be pickled by Windows multiprocessing.

`tests/fixtures/cec2014_legacy_samples.json` records 270 evaluations of the
old validation DLL: zero, first shift vector and a deterministic spread vector
for F1..F30 in 10, 30 and 100 dimensions. The regression tests use these
recorded results without requiring the old `EAO` folder.
