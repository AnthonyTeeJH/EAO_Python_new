"""CEC2014 functions used by the legacy benchmark validation experiments.

The bundled native evaluator and its input files are copied unchanged from
EAO/cec14_benchmark.  The default result is the objective error, f(x) - 100 *
function_id, matching EAO/validation/cec14_functions.py.
"""

import ctypes
import math
import operator
import os
from pathlib import Path
import struct
import sys
import threading


CEC2014_DIR = Path(__file__).resolve().parent / "cec2014"
CEC2014_DATA_DIR = CEC2014_DIR / "input_data"
SUPPORTED_DIMENSIONS = (2, 10, 20, 30, 50, 100)

# The native library caches one (dimension, function) pair and uses global
# scratch buffers.  A lock therefore covers every native evaluation, including
# the temporary cwd change needed by its hard-coded input_data paths.
_NATIVE_LOCK = threading.RLock()
_native_library = None
_native_function = None
_active_key = None


def _integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _required_data_files(dim, func_num):
    filenames = [f"M_{func_num}_D{dim}.txt", f"shift_data_{func_num}.txt"]
    if 17 <= func_num <= 22 or func_num in (29, 30):
        filenames.append(f"shuffle_data_{func_num}_D{dim}.txt")
    return [CEC2014_DATA_DIR / name for name in filenames]


def _get_native_function():
    global _native_library, _native_function
    if _native_function is None:
        if sys.platform != "win32" or struct.calcsize("P") != 8:
            raise RuntimeError(
                "The legacy CEC2014 evaluator requires 64-bit Python on Windows "
                "(the bundled native library is a Windows x64 DLL)."
            )
        library_path = CEC2014_DIR / "cec14_test_func.dll"
        if not library_path.is_file():
            raise FileNotFoundError(f"Missing CEC2014 evaluator: {library_path}")
        try:
            _native_library = ctypes.CDLL(str(library_path))
        except OSError as exc:
            raise RuntimeError(
                f"Cannot load the bundled CEC2014 evaluator: {library_path}"
            ) from exc
        _native_function = _native_library.cec14_test_func
        _native_function.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        _native_function.restype = None
    return _native_function


class cec14_benchmark:
    """A pickle-safe CEC2014 problem with the legacy ``test(x)`` interface.

    ``dim`` is one of 2, 10, 20, 30, 50 or 100 and ``func_num`` is in 1..30.
    Hybrid functions F17..F22, F29 and F30 are unavailable in two dimensions.
    The search interval is [-100, 100] for each variable.  By default ``test``
    returns error above the official bias; pass ``subtract_bias=False`` to
    obtain the raw objective.  No native handle is stored in the instance, so
    it can be sent to Windows multiprocessing workers.

    The original DLL opens relative input paths while initializing a function.
    This wrapper briefly changes the process cwd under a module lock when the
    active function or dimension changes, then restores it in ``finally``.
    Steady-state evaluations do not change cwd.  Use separate processes for
    concurrent evaluations, as in the benchmark runner.
    """

    lb = -100.0
    ub = 100.0

    def __init__(self, dim: int, func_num: int, *, subtract_bias: bool = True):
        self.dim = _integer(dim, "dim")
        self.func_num = _integer(func_num, "func_num")
        if self.dim not in SUPPORTED_DIMENSIONS:
            raise ValueError(f"CEC2014 dimension must be one of {SUPPORTED_DIMENSIONS}")
        if not 1 <= self.func_num <= 30:
            raise ValueError("CEC2014 function number must be in 1..30")
        if self.dim == 2 and (17 <= self.func_num <= 22 or self.func_num in (29, 30)):
            raise ValueError(f"CEC2014 F{self.func_num} is not defined for dimension 2")
        if not isinstance(subtract_bias, bool):
            raise ValueError("subtract_bias must be a boolean")
        self.subtract_bias = subtract_bias
        self.bias = float(100 * self.func_num)
        self.optimum = 0.0 if self.subtract_bias else self.bias
        self.objective_scale = "error" if self.subtract_bias else "raw"
        for path in _required_data_files(self.dim, self.func_num):
            if not path.is_file():
                raise FileNotFoundError(f"Missing CEC2014 input file: {path}")

    def test(self, x):
        try:
            coordinates = tuple(float(value) for value in x)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("CEC2014 coordinates must be finite numbers") from exc
        if len(coordinates) != self.dim:
            raise ValueError(
                f"CEC2014 F{self.func_num} expects {self.dim} coordinates, "
                f"received {len(coordinates)}"
            )
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("CEC2014 coordinates must be finite numbers")

        values = (ctypes.c_double * self.dim)(*coordinates)
        result = ctypes.c_double()
        global _active_key
        key = (self.dim, self.func_num)
        with _NATIVE_LOCK:
            function = _get_native_function()
            if _active_key != key:
                previous_cwd = os.getcwd()
                try:
                    os.chdir(CEC2014_DIR)
                    function(values, ctypes.byref(result), self.dim, 1, self.func_num)
                finally:
                    os.chdir(previous_cwd)
                _active_key = key
            else:
                function(values, ctypes.byref(result), self.dim, 1, self.func_num)
        value = result.value - self.bias if self.subtract_bias else result.value
        if not math.isfinite(value):
            raise ValueError(f"CEC2014 F{self.func_num} returned a non-finite objective")
        return value


# A conventional spelling is available without breaking legacy imports.
CEC2014Benchmark = cec14_benchmark
