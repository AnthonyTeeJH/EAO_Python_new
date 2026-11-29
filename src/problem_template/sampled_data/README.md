# Fixed sampled continuous benchmark problems

These are the original 30-problem random continuous test suites for 10 and
30 dimensions from `EAO/Results/gen_prob_set`. All problem genes and native
evaluator bytes were copied unchanged. `manifest.json` records their source,
size, SHA256, objective convention and bounds.

The evaluator is specifically `EAO/validation/comp_problem.dll`. Its SHA256 is
`6c5c943d0e557ff264080ad3d50e5d08d4d4407faa6d65ce56a62a76ffd8df50`.
The DLLs under the old `EAO/src` and `EAO/problem` directories differ. Using
the validation DLL preserves the formula used by historical reference runs.
The corresponding composite C/C++ source was not found in the old project;
`comp_problem_new_legacy.py` is an unchanged copy of its original Python
wrapper, retained for provenance. The new implementation does not import it.

Use `from src.problem_template.sampled_benchmark import SampledBenchmark`,
then `SampledBenchmark(10, 1).test([0.0] * 10)`. Problem IDs are 1..30 and
all coordinates must lie in [-5, 5]. The result is the raw composite objective
with no CEC bias subtraction or additional normalization.

`load_sampled_problems(10)` returns fresh copies of all 30 original genes.
Each load verifies the dataset and native DLL against `manifest.json`, which
is exported as `DATA_MANIFEST` for benchmark provenance and resume checks.
The implementation follows the old init/eval/delete sequence and protects
the native global state with a lock. Objects contain no DLL handle and can
be pickled by Windows spawn. The bundled DLL requires Windows x64 and does
not read any external data files or change the caller's working directory.

`tests/fixtures/sampled_legacy_samples.json` records 300 outputs obtained
directly from the original validation wrapper: each of the 60 problems at
zero, lower/upper bounds, a fixed spread vector and its first active shift.
The tests compare these values without requiring the old `EAO` directory.
