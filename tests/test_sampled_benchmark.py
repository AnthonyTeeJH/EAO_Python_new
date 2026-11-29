"""Sampled benchmarks must preserve the historical validation objectives."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.problem_template import sampled_benchmark as sampled


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sampled_legacy_samples.json"
NATIVE_SUPPORTED = sys.platform == "win32" and struct.calcsize("P") == 8


@contextmanager
def copied_bundle():
    with tempfile.TemporaryDirectory(prefix="eao-sampled-test-") as directory:
        root = Path(directory)
        manifest = json.loads(sampled.DATA_MANIFEST.read_text())
        assets = [*manifest["datasets"].values(), manifest["native_evaluator"], manifest["legacy_python_wrapper"]]
        for asset in assets:
            shutil.copy2(sampled.DATA_MANIFEST.parent / asset["path"], root / asset["path"])
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with patch.object(sampled, "DATA_MANIFEST", manifest_path):
            yield root, manifest


def change_dataset(root, manifest, rows):
    asset = manifest["datasets"]["10"]
    content = pickle.dumps(rows)
    (root / asset["path"]).write_bytes(content)
    asset["size_bytes"] = len(content)
    asset["sha256"] = hashlib.sha256(content).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def sample_points(dim, gene):
    active = next(i for i, function_id in enumerate(gene[:5]) if function_id != -1)
    return {
        "zero": [0.0] * dim,
        "lower": [-5.0] * dim,
        "upper": [5.0] * dim,
        "spread": [-4.0 + 8.0 * (i + 1) / (dim + 1) for i in range(dim)],
        "first_active_shift": gene[5 + active * dim:5 + (active + 1) * dim],
    }


class SampledDataTests(unittest.TestCase):
    def test_original_datasets_have_exactly_30_correctly_sized_genes(self):
        fixture = json.loads(FIXTURE_PATH.read_text())
        manifest = json.loads(sampled.DATA_MANIFEST.read_text())
        self.assertEqual(manifest["objective_scale"], "raw_composite_objective")
        for dim in (10, 30):
            rows = sampled.load_sampled_problems(dim)
            self.assertEqual(len(rows), 30)
            self.assertEqual({len(row) for row in rows}, {5 * (dim + 2)})
            asset = manifest["datasets"][str(dim)]
            self.assertEqual(asset["sha256"], fixture["dataset_sha256"][str(dim)])
        self.assertEqual(manifest["native_evaluator"]["sha256"], fixture["source_dll_sha256"])

    def test_loading_returns_independent_original_gene_lists(self):
        original = sampled.load_sampled_problems(10)
        changed = sampled.load_sampled_problems(10)
        changed[0][0] = 99
        changed.pop()
        self.assertEqual(sampled.load_sampled_problems(10), original)

    def test_rejects_unsupported_dimensions_and_problem_ids(self):
        for dimension in (2, 20, 100, 10.0, True, None):
            with self.subTest(dimension=dimension):
                with self.assertRaises(ValueError):
                    sampled.load_sampled_problems(dimension)
        for problem_id in (0, 31, 1.0, True, None):
            with self.subTest(problem_id=problem_id):
                with self.assertRaises(ValueError):
                    sampled.SampledBenchmark(10, problem_id)

    def test_dataset_byte_tampering_is_detected_even_at_same_file_size(self):
        with copied_bundle() as (root, manifest):
            path = root / manifest["datasets"]["10"]["path"]
            changed = bytearray(path.read_bytes())
            changed[-1] ^= 1
            path.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                sampled.load_sampled_problems(10)

    def test_dll_byte_tampering_is_detected_before_loading_native_code(self):
        with copied_bundle() as (root, manifest):
            path = root / manifest["native_evaluator"]["path"]
            changed = bytearray(path.read_bytes())
            changed[0] ^= 1
            path.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                sampled.load_sampled_problems(10)
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                sampled.SampledBenchmark(10, 1)

    def test_invalid_gene_structure_is_rejected_after_hash_verification(self):
        original = sampled.load_sampled_problems(10)
        alterations = {
            "missing_problem": lambda rows: rows.pop(),
            "wrong_length": lambda rows: rows[0].pop(),
            "inactive_problem": lambda rows: rows[0].__setitem__(slice(0, 5), [-1] * 5),
            "invalid_function": lambda rows: rows[0].__setitem__(0, 7),
            "invalid_shift": lambda rows: rows[0].__setitem__(5, 6.0),
            "invalid_sigma": lambda rows: rows[0].__setitem__(-1, 3.0),
            "nonfinite": lambda rows: rows[0].__setitem__(5, math.nan),
        }
        for name, alter in alterations.items():
            with self.subTest(case=name), copied_bundle() as (root, manifest):
                rows = [list(row) for row in original]
                alter(rows)
                change_dataset(root, manifest, rows)
                with self.assertRaises(ValueError):
                    sampled.load_sampled_problems(10)

    def test_instance_construction_and_pickle_do_not_load_the_dll(self):
        with patch.object(sampled, "_get_native_library") as native:
            problem = sampled.SampledBenchmark(30, 17)
            restored = pickle.loads(pickle.dumps(problem))
            self.assertEqual(vars(restored), vars(problem))
            self.assertEqual(restored.lb, -5.0)
            self.assertEqual(restored.ub, 5.0)
            self.assertEqual(restored.objective_scale, "raw_composite_objective")
            native.assert_not_called()

    def test_bad_vectors_are_rejected_before_entering_the_dll(self):
        problem = sampled.SampledBenchmark(10, 1)
        with patch.object(sampled, "_get_native_library") as native:
            for vector in (None, [0.0] * 9, [0.0] * 11, [math.nan] * 10, [math.inf] * 10, ["bad"] * 10, [5.01] * 10, [-5.01] * 10):
                with self.subTest(vector=vector), self.assertRaises(ValueError):
                    problem.test(vector)
            native.assert_not_called()

    def test_native_state_is_deleted_when_evaluation_raises(self):
        problem = sampled.SampledBenchmark(10, 1)
        library = SimpleNamespace(
            init_problem=Mock(),
            eval_problem=Mock(side_effect=RuntimeError("native evaluation failed")),
            delete_problem=Mock(),
        )
        with patch.object(sampled, "_get_native_library", return_value=library):
            with self.assertRaisesRegex(RuntimeError, "native evaluation failed"):
                problem.test([0.0] * 10)
        library.init_problem.assert_called_once()
        library.delete_problem.assert_called_once()

    def test_nonfinite_native_output_is_rejected_after_cleanup(self):
        problem = sampled.SampledBenchmark(10, 1)
        library = SimpleNamespace(init_problem=Mock(), eval_problem=Mock(return_value=math.nan), delete_problem=Mock())
        with patch.object(sampled, "_get_native_library", return_value=library):
            with self.assertRaisesRegex(ValueError, "non-finite objective"):
                problem.test([0.0] * 10)
        library.delete_problem.assert_called_once()


@unittest.skipUnless(NATIVE_SUPPORTED, "The historical sampled evaluator is a Windows x64 DLL")
class SampledNativeRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE_PATH.read_text())
        cls.expected = {
            (case["dimension"], case["problem_id"]): case["objectives"]
            for case in cls.fixture["cases"]
        }

    def test_all_60_problems_match_300_original_validation_results(self):
        for case in self.fixture["cases"]:
            dim, problem_id = case["dimension"], case["problem_id"]
            problem = sampled.SampledBenchmark(dim, problem_id)
            for name, vector in sample_points(dim, problem.gene).items():
                with self.subTest(dimension=dim, problem_id=problem_id, point=name):
                    self.assertEqual(problem.test(vector), case["objectives"][name])

    def test_interleaved_dimensions_problems_and_threads_preserve_native_state(self):
        keys = [(10, 1), (30, 17), (30, 30), (10, 30)] * 4

        def evaluate(key):
            dim, problem_id = key
            return sampled.SampledBenchmark(dim, problem_id).test([0.0] * dim)

        previous = Path.cwd()
        with ThreadPoolExecutor(max_workers=3) as executor:
            actual = list(executor.map(evaluate, keys))
        self.assertEqual(actual, [self.expected[key]["zero"] for key in keys])
        self.assertEqual(Path.cwd(), previous)

    def test_pickle_round_trip_evaluates_from_unrelated_cwd(self):
        problem = pickle.loads(pickle.dumps(sampled.SampledBenchmark(30, 30)))
        previous = Path.cwd()
        try:
            unrelated = Path(__file__).resolve().parents[2]
            os.chdir(unrelated)
            self.assertEqual(problem.test([0.0] * 30), self.expected[30, 30]["zero"])
            self.assertEqual(Path.cwd(), unrelated)
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
