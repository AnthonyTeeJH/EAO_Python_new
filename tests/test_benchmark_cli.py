"""Validate the adapter between benchmark checkpoints and statistical reports."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.benchmark import build_parser, compare_benchmark, load_completed_results, _configure_threads


class BenchmarkCheckpointAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="eao_benchmark_adapter_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = {
            "schema_version": 1,
            "suite": "CEC2014",
            "objective_scale": "cec_error_f_minus_100F",
            "dimension": 10,
            "seed": 2026,
            "max_evaluations": 30000,
            "runs": 3,
            "function_ids": [17, 1],
            "team": [
                {"solver_id": 5, "round": 2, "gene": [0] * 11},
                {"solver_id": 9, "round": 4, "gene": [0] * 11},
            ],
        }
        self.records = [
            {
                "solver_id": member["solver_id"], "round": member["round"],
                "function_id": fid, "run_id": run_id,
                "objective": member["solver_id"] * 100 + fid * 10 + run_id,
            }
            for member in self.manifest["team"]
            for fid in self.manifest["function_ids"]
            for run_id in range(1, 4)
        ][::-1]
        self._write()

    def _write(self):
        for name, data in (("manifest.json", self.manifest), ("records.json", self.records)):
            (self.root / name).write_text(json.dumps(data), encoding="utf-8")

    def test_unsorted_records_preserve_saved_team_function_and_run_order(self):
        manifest, values = load_completed_results(self.root)
        self.assertEqual(values.shape, (2, 2, 3))
        self.assertEqual(manifest["function_ids"], [17, 1])
        self.assertEqual(values[0, 0].tolist(), [671.0, 672.0, 673.0])
        self.assertEqual(values[1, 1].tolist(), [911.0, 912.0, 913.0])

    def test_incomplete_checkpoint_cannot_be_compared(self):
        self.records.pop()
        self._write()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            load_completed_results(self.root)

    def test_duplicate_record_does_not_hide_a_missing_run(self):
        self.records[-1] = self.records[0].copy()
        self._write()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_completed_results(self.root)

    def test_nonfinite_objectives_are_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(objective=bad):
                self.records[0]["objective"] = bad
                self._write()
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    load_completed_results(self.root)

    def test_unknown_task_and_non_numeric_score_are_rejected(self):
        original = self.records[0].copy()
        for changed in ({"run_id": 0}, {"function_id": 31}, {"solver_id": 10},
                        {"objective": True}, {"objective": "1.0"}):
            with self.subTest(changed=changed):
                self.records[0] = {**original, **changed}
                self._write()
                with self.assertRaises(ValueError):
                    load_completed_results(self.root)

    def test_unshifted_objective_scale_cannot_be_mixed_with_reference_errors(self):
        self.manifest["objective_scale"] = "raw_cec_objective"
        self._write()
        with self.assertRaisesRegex(ValueError, "objective scale"):
            load_completed_results(self.root)

    def test_sampled_suite_accepts_raw_objectives_and_rejects_cec_error_scale(self):
        self.manifest.update(suite="SAMPLED", objective_scale="raw_composite_objective")
        self._write()
        manifest, values = load_completed_results(self.root)
        self.assertEqual(manifest["suite"], "SAMPLED")
        self.assertEqual(values.shape, (2, 2, 3))
        self.manifest["objective_scale"] = "cec_error_f_minus_100F"
        self._write()
        with self.assertRaisesRegex(ValueError, "objective scale"):
            load_completed_results(self.root)

    def test_compare_dispatches_sampled_manifest_to_sampled_references(self):
        self.manifest.update(suite="SAMPLED", objective_scale="raw_composite_objective")
        self._write()
        references = self.root / "sampled_references"
        with patch("src.validation.comparison.get_reference_dir", return_value=references) as choose, \
                patch("src.validation.comparison.compare_results") as compare:
            result = compare_benchmark(self.root, output_dir=self.root)
        self.assertEqual(result, self.root)
        choose.assert_called_once_with("sampled")
        self.assertEqual(compare.call_args.args[2], references)
        self.assertEqual(compare.call_args.kwargs["suite"], "sampled")
        context = json.loads((self.root / "benchmark_context.json").read_text(encoding="utf-8"))
        self.assertEqual(context["suite"], "SAMPLED")
        self.assertEqual(context["objective_scale"], "raw_composite_objective")


class BenchmarkCliConfigurationTests(unittest.TestCase):
    def test_default_protocol_is_30_runs_with_two_workers(self):
        args = build_parser().parse_args(["run", "--experiment", "example"])
        self.assertEqual((args.dimension, args.runs, args.workers), (10, 30, 2))
        self.assertEqual(args.suite, "cec2014")
        self.assertIsNone(args.budget)
        self.assertIsNone(args.functions)
        self.assertFalse(args.no_compare)

    def test_sampled_10d_30d_and_cec_30d_protocols_are_selectable(self):
        for suite, dimension in (("sampled", 10), ("sampled", 30), ("cec2014", 30)):
            with self.subTest(suite=suite, dimension=dimension):
                args = build_parser().parse_args([
                    "run", "--experiment", "example", "--suite", suite,
                    "--dimension", str(dimension),
                ])
                self.assertEqual((args.suite, args.dimension, args.runs), (suite, dimension, 30))

    def test_native_threads_are_limited_before_workers_inherit_the_environment(self):
        with patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "28"}):
            _configure_threads()
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                self.assertEqual(os.environ[name], "1")


if __name__ == "__main__":
    unittest.main()
