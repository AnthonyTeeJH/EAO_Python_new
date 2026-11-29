"""Fixed sampled continuous problems evaluated by the legacy validation DLL.

These problems intentionally use EAO/validation/comp_problem.dll, whose binary
differs from the DLLs under the old src/problem directories.  Results are raw
composite objectives, matching the stored historical reference experiments.
"""

import ctypes
import hashlib
import json
import math
import operator
from pathlib import Path
import pickle
import struct
import sys
import threading


DATA_DIR = Path(__file__).resolve().parent / "sampled_data"
DATA_MANIFEST = DATA_DIR / "manifest.json"
SUPPORTED_DIMENSIONS = (10, 30)
PROBLEM_COUNT = 30
COMPONENT_SLOTS = 5

_NATIVE_LOCK = threading.RLock()
_native_library = None


def _integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _dimension(value):
    dimension = _integer(value, "dimension")
    if dimension not in SUPPORTED_DIMENSIONS:
        raise ValueError(f"Sampled benchmark dimension must be one of {SUPPORTED_DIMENSIONS}")
    return dimension


def _read_manifest():
    with DATA_MANIFEST.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (
        manifest.get("suite") != "SAMPLED"
        or manifest.get("objective_scale") != "raw_composite_objective"
        or manifest.get("component_slots") != COMPONENT_SLOTS
        or manifest.get("bounds") != [-5.0, 5.0]
    ):
        raise ValueError("Invalid sampled benchmark asset manifest")
    return manifest


def _verified_asset(asset):
    relative = Path(asset["path"])
    root = DATA_MANIFEST.resolve().parent
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError("Sampled benchmark asset path must remain inside sampled_data")
    content = path.read_bytes()
    if (
        len(content) != asset["size_bytes"]
        or hashlib.sha256(content).hexdigest() != asset["sha256"]
    ):
        raise ValueError(f"Sampled benchmark asset SHA256 mismatch: {path.name}")
    return path, content


def _validated_dataset(dimension):
    dimension = _dimension(dimension)
    manifest = _read_manifest()
    asset = manifest["datasets"][str(dimension)]
    _, data = _verified_asset(asset)
    # Validate the native formula alongside the data.  Benchmark manifests can
    # then pin this manifest hash without silently accepting a replaced DLL.
    _verified_asset(manifest["native_evaluator"])
    rows = pickle.loads(data)
    gene_length = COMPONENT_SLOTS * (dimension + 2)
    if (
        asset.get("problem_count") != PROBLEM_COUNT
        or asset.get("gene_length") != gene_length
        or not isinstance(rows, list)
        or len(rows) != PROBLEM_COUNT
    ):
        raise ValueError("The sampled dataset must contain exactly 30 problem genes")
    for index, row in enumerate(rows, 1):
        if not isinstance(row, list) or len(row) != gene_length:
            raise ValueError(f"Sampled problem {index} must contain {gene_length} genes")
        try:
            numbers = [float(value) for value in row]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Sampled problem {index} contains an invalid gene") from exc
        if not all(math.isfinite(value) for value in numbers):
            raise ValueError(f"Sampled problem {index} contains a non-finite gene")
        function_ids = numbers[:COMPONENT_SLOTS]
        if (
            any(value != int(value) or not -1 <= value <= 6 for value in function_ids)
            or all(value == -1 for value in function_ids)
            or any(not -5.0 <= value <= 5.0 for value in numbers[COMPONENT_SLOTS:-COMPONENT_SLOTS])
            or any(not -2.0 <= value <= 2.0 for value in numbers[-COMPONENT_SLOTS:])
        ):
            raise ValueError(f"Sampled problem {index} contains an out-of-range gene")
    return rows


def load_sampled_problems(dimension):
    """Return the 30 original genes after verifying dataset and DLL SHA256.

    Each call reads and verifies the actual asset bytes and returns independent
    lists.  This also serves as the benchmark runner's dataset identity check.
    """
    return _validated_dataset(dimension)


def _get_native_library():
    global _native_library
    if _native_library is None:
        if sys.platform != "win32" or struct.calcsize("P") != 8:
            raise RuntimeError("The legacy sampled evaluator requires 64-bit Python on Windows")
        manifest = _read_manifest()
        path, _ = _verified_asset(manifest["native_evaluator"])
        try:
            library = ctypes.CDLL(str(path))
        except OSError as exc:
            raise RuntimeError(f"Cannot load the legacy sampled evaluator: {path}") from exc
        library.init_problem.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ]
        library.init_problem.restype = None
        library.eval_problem.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        library.eval_problem.restype = ctypes.c_double
        library.delete_problem.argtypes = []
        library.delete_problem.restype = None
        _native_library = library
    return _native_library


class SampledBenchmark:
    """A 1-based problem from the fixed 10D or 30D sampled test suite.

    ``test(x)`` follows the old init/eval/delete sequence for every evaluation,
    with bounds [-5, 5].  It returns the unmodified composite objective; there
    is no CEC function bias or per-problem normalization.  Native handles are
    process-local, so instances can be pickled for Windows spawn workers.
    """

    lb = -5.0
    ub = 5.0
    suite = "SAMPLED"
    objective_scale = "raw_composite_objective"

    def __init__(self, dim, problem_id):
        self.dim = _dimension(dim)
        self.problem_id = _integer(problem_id, "problem_id")
        if not 1 <= self.problem_id <= PROBLEM_COUNT:
            raise ValueError("Sampled benchmark problem_id must be in 1..30")
        self.gene = tuple(load_sampled_problems(self.dim)[self.problem_id - 1])
        self.sel_num = COMPONENT_SLOTS

    def test(self, x):
        try:
            coordinates = tuple(float(value) for value in x)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Sampled benchmark coordinates must be finite numbers") from exc
        if len(coordinates) != self.dim:
            raise ValueError(f"Sampled problem {self.problem_id} expects {self.dim} coordinates")
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("Sampled benchmark coordinates must be finite numbers")
        if any(value < self.lb or value > self.ub for value in coordinates):
            raise ValueError("Sampled benchmark coordinates must lie in [-5, 5]")

        parameters = (ctypes.c_double * len(self.gene))(*self.gene)
        values = (ctypes.c_double * self.dim)(*coordinates)
        # init_problem and eval_problem share a global native problem pointer.
        # Keep initialization, evaluation and deletion in one critical section.
        with _NATIVE_LOCK:
            library = _get_native_library()
            library.init_problem(parameters, len(self.gene), self.sel_num, self.dim, self.lb, self.ub)
            try:
                result = float(library.eval_problem(values, self.dim))
            finally:
                library.delete_problem()
        if not math.isfinite(result):
            raise ValueError(f"Sampled problem {self.problem_id} returned a non-finite objective")
        return result
