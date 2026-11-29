"""The migrated benchmark evaluator must reproduce the old validation suite."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import struct
import sys
import unittest
from unittest.mock import Mock, patch

from src.problem_template import benchmark


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "cec2014_legacy_samples.json"
NATIVE_SUPPORTED = sys.platform == "win32" and struct.calcsize("P") == 8


def shift_vector(dim, function_id):
    path = benchmark.CEC2014_DATA_DIR / f"shift_data_{function_id}.txt"
    return [float(value) for value in path.read_text().splitlines()[0].split()[:dim]]


class CEC2014InputTests(unittest.TestCase):
    def test_rejects_unsupported_dimensions_and_function_ids(self):
        for dim, function_id in ((3, 1), (0, 1), (10, 0), (10, 31), (10.0, 1), (True, 1)):
            with self.subTest(dim=dim, function_id=function_id):
                with self.assertRaises(ValueError):
                    benchmark.cec14_benchmark(dim, function_id)
        for function_id in (*range(17, 23), 29, 30):
            with self.subTest(function_id=function_id):
                with self.assertRaisesRegex(ValueError, "not defined"):
                    benchmark.cec14_benchmark(2, function_id)

    def test_rejects_bad_vectors_before_entering_native_code(self):
        problem = benchmark.cec14_benchmark(10, 1)
        with patch.object(benchmark, "_get_native_function") as native:
            for vector in (None, [0.0] * 9, [0.0] * 11, [math.nan] * 10, [math.inf] * 10, ["bad"] * 10):
                with self.subTest(vector=vector):
                    with self.assertRaises(ValueError):
                        problem.test(vector)
            native.assert_not_called()

    def test_missing_input_data_is_reported_before_native_loading(self):
        with patch.object(benchmark, "CEC2014_DATA_DIR", Path(__file__) / "missing"):
            with self.assertRaisesRegex(FileNotFoundError, "CEC2014 input file"):
                benchmark.cec14_benchmark(10, 17)

    def test_objects_are_pickle_safe_and_constructor_does_not_load_dll(self):
        with patch.object(benchmark, "_get_native_function") as native:
            problem = benchmark.cec14_benchmark(30, 29)
            restored = pickle.loads(pickle.dumps(problem))
            self.assertEqual(vars(restored), vars(problem))
            native.assert_not_called()

    def test_all_bundled_assets_match_their_original_hashes(self):
        manifest = json.loads((benchmark.CEC2014_DIR / "assets_manifest.json").read_text())
        self.assertEqual(len(manifest["files"]), 362)
        for asset in manifest["files"]:
            with self.subTest(path=asset["path"]):
                data = (benchmark.CEC2014_DIR / asset["path"]).read_bytes()
                self.assertEqual(len(data), asset["size_bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), asset["sha256"])

    def test_cwd_is_restored_if_native_initialization_raises(self):
        previous = os.getcwd()
        failure = Mock(side_effect=RuntimeError("native error"))
        with patch.object(benchmark, "_active_key", None), patch.object(benchmark, "_native_function", failure):
            with self.assertRaisesRegex(RuntimeError, "native error"):
                benchmark.cec14_benchmark(10, 17).test([0.0] * 10)
        self.assertEqual(os.getcwd(), previous)


@unittest.skipUnless(NATIVE_SUPPORTED, "The original evaluator is a Windows x64 DLL")
class CEC2014NativeRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE_PATH.read_text())
        cls.expected = {
            (case["dimension"], case["function_id"]): case["errors"]
            for case in cls.fixture["cases"]
        }

    def test_all_30_functions_match_270_recorded_legacy_evaluations(self):
        for case in self.fixture["cases"]:
            dim, function_id = case["dimension"], case["function_id"]
            problem = benchmark.cec14_benchmark(dim, function_id)
            points = {
                "zero": [0.0] * dim,
                "shift": shift_vector(dim, function_id),
                "spread": [-90.0 + 180.0 * (i + 1) / (dim + 1) for i in range(dim)],
            }
            for name, vector in points.items():
                with self.subTest(dim=dim, function_id=function_id, point=name):
                    self.assertEqual(problem.test(vector), case["errors"][name])

    def test_repeated_switches_of_function_and_dimension_from_unrelated_cwd(self):
        previous = Path.cwd()
        unrelated = Path(__file__).resolve().parents[2]
        try:
            os.chdir(unrelated)
            for dim, function_id in ((10, 17), (30, 29), (100, 30), (10, 1), (30, 17), (10, 17)) * 2:
                problem = benchmark.cec14_benchmark(dim, function_id)
                self.assertEqual(problem.test([0.0] * dim), self.expected[dim, function_id]["zero"])
                self.assertEqual(Path.cwd(), unrelated)
        finally:
            os.chdir(previous)

    def test_raw_objective_and_error_have_exactly_the_official_bias_difference(self):
        for dim, function_id in ((10, 1), (30, 17), (100, 29)):
            error = benchmark.cec14_benchmark(dim, function_id)
            raw = benchmark.cec14_benchmark(dim, function_id, subtract_bias=False)
            vector = shift_vector(dim, function_id)
            self.assertEqual(raw.test(vector) - error.test(vector), 100 * function_id)
            self.assertEqual(error.optimum, 0.0)
            self.assertEqual(raw.optimum, 100.0 * function_id)

    def test_repeated_native_calls_do_not_change_cwd(self):
        problem = benchmark.cec14_benchmark(10, 12)
        problem.test([0.0] * 10)
        with patch.object(benchmark.os, "chdir") as change_directory:
            self.assertEqual(problem.test([0.0] * 10), self.expected[10, 12]["zero"])
            self.assertEqual(problem.test(shift_vector(10, 12)), self.expected[10, 12]["shift"])
            change_directory.assert_not_called()

    def test_interleaved_thread_calls_use_the_correct_native_global_buffers(self):
        keys = [(10, 1), (30, 17), (100, 29), (10, 30)] * 3

        def evaluate(key):
            dim, function_id = key
            return benchmark.cec14_benchmark(dim, function_id).test([0.0] * dim)

        with ThreadPoolExecutor(max_workers=3) as executor:
            values = list(executor.map(evaluate, keys))
        self.assertEqual(values, [self.expected[key]["zero"] for key in keys])


if __name__ == "__main__":
    unittest.main()
