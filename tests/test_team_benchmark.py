"""Regression tests for independent runs, durable checkpoints, and team export."""

import json
import hashlib
from pathlib import Path
import pickle
import shutil
import sys
import types
import unittest
import uuid
from unittest.mock import Mock, patch

from src.validation import team_benchmark as benchmark


GENE = [0, 4, 2, 1, 2, 6, 5, 3, 2, 1, 1]


def fake_run(task):
    record = {key: task[key] for key in ("solver_id", "round", "function_id", "run_id", "seed")}
    record.update(objective=float(task["solver_id"] * 100 + task["function_id"] + task["run_id"] / 100),
                  evaluations=task["max_evaluations"], seconds=0.01)
    return record


class TeamBenchmarkTests(unittest.TestCase):
    def setUp(self):
        workspace = Path(__file__).resolve().parents[1]
        self.temp_path = workspace / (".benchmark_test_" + uuid.uuid4().hex)
        self.temp_path.mkdir()
        self.temp_path.resolve().relative_to(workspace)
        self.addCleanup(shutil.rmtree, self.temp_path)
        self.experiment = self.temp_path / "experiment"
        self.experiment.mkdir()
        self.source = self.experiment / "rounds_summary.json"
        self.source.write_text(json.dumps([
            {"round": 1, "best_solver_gene": GENE},
            {"round": 2, "best_solver_gene": GENE},
        ]), encoding="utf-8")
        self.output = self.temp_path / "benchmark"

    def run_fake(self, **kwargs):
        options = dict(function_ids=[2, 1], runs=2, workers=1, max_evaluations=40)
        options.update(kwargs)
        with patch.object(benchmark, "_run_benchmark_task", side_effect=fake_run):
            return benchmark.run_team_benchmark(self.experiment, self.output, **options)

    def test_round_winners_preserve_order_and_duplicate_genes(self):
        team = benchmark.load_solver_team(self.experiment)
        self.assertEqual([1, 2], [solver["solver_id"] for solver in team])
        self.assertEqual([1, 2], [solver["round"] for solver in team])
        self.assertEqual(team[0]["gene"], team[1]["gene"])
        team[0]["gene"][0] = 1
        self.assertEqual(0, team[1]["gene"][0])

    def test_invalid_gene_and_multiobjective_config_are_rejected(self):
        invalid_genes = [GENE[:-1], [True] + GENE[1:], [3] + GENE[1:], [0.2] + GENE[1:]]
        for gene in invalid_genes:
            with self.subTest(gene=gene):
                self.source.write_text(json.dumps([{"round": 1, "best_solver_gene": gene}]))
                with self.assertRaises(ValueError):
                    benchmark.load_solver_team(self.experiment)
        self.source.write_text(json.dumps([{"round": 1, "best_solver_gene": GENE}]))
        (self.experiment / "config_dump.yaml").write_text("mode: multi\n")
        with self.assertRaisesRegex(ValueError, "single-objective"):
            benchmark.load_solver_team(self.experiment)

    def test_each_task_has_distinct_reproducible_seed_and_complete_snapshots(self):
        progress = []
        self.assertEqual(self.output, self.run_fake(progress=lambda record, count, total: progress.append((record, count, total))))
        records = json.loads((self.output / "records.json").read_text())
        manifest = json.loads((self.output / "manifest.json").read_text())
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(8, len(records))
        self.assertEqual(8, len({record["seed"] for record in records}))
        self.assertEqual((8, 8), progress[-1][1:])
        self.assertEqual([1, 2], manifest["function_ids"])
        self.assertEqual(benchmark.OBJECTIVE_SCALE, manifest["objective_scale"])
        self.assertTrue(summary["complete"])
        self.assertEqual(8, summary["completed_tasks"])
        self.assertEqual(0, summary["std_ddof"])
        self.assertAlmostEqual(0.005, summary["results"][0]["benchmarks"][0]["std"])
        self.assertEqual([], list(self.output.glob("*.pickle")))
        for record in records:
            self.assertEqual(benchmark.task_seed(manifest["seed"], record["solver_id"],
                                               record["function_id"], record["run_id"], 2), record["seed"])

    def test_existing_results_require_explicit_resume_and_settings_match(self):
        self.run_fake()
        with self.assertRaises(FileExistsError):
            self.run_fake()
        for changed in ({"seed": 12}, {"runs": 1}, {"dimension": 30},
                        {"max_evaluations": 41}, {"function_ids": [1]}):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "Cannot resume"):
                self.run_fake(resume=True, **changed)
        with patch.object(benchmark, "_run_benchmark_task") as worker:
            benchmark.run_team_benchmark(self.experiment, self.output, function_ids=[1, 2],
                                         runs=2, workers=2, max_evaluations=40, resume=True)
            worker.assert_not_called()

    def test_cec_manifest_preserves_existing_schema_and_explicit_suite_resumes(self):
        self.run_fake()
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual({"schema_version", "suite", "objective_scale", "dimension", "runs",
                          "max_evaluations", "seed", "function_ids", "team", "source", "expected_tasks"},
                         set(manifest))
        self.assertEqual("CEC2014", manifest["suite"])
        self.assertEqual("cec_error_f_minus_100F", manifest["objective_scale"])
        with patch.object(benchmark, "_run_benchmark_task") as worker:
            benchmark.run_team_benchmark(self.experiment, self.output, suite="cec2014", function_ids=[1, 2],
                                         runs=2, workers=2, max_evaluations=40, resume=True)
            worker.assert_not_called()

    def test_sampled_manifest_budgets_and_default_output(self):
        identity = {"manifest_path": "sampled_data/manifest.json", "manifest_sha256": "fixed-data-hash"}
        for dimension, budget in ((10, 30000), (30, 100000)):
            with self.subTest(dimension=dimension), patch.object(
                    benchmark, "_sampled_dataset_identity", return_value=identity) as dataset:
                with patch.object(benchmark, "_run_benchmark_task", side_effect=fake_run) as worker:
                    output = benchmark.run_team_benchmark(self.experiment, suite="sampled", dimension=dimension,
                                                          function_ids=[1], runs=1, workers=1)
                manifest = json.loads((output / "manifest.json").read_text())
                self.assertEqual(self.experiment / "benchmark" / f"sampled_{dimension}D", output)
                self.assertEqual("SAMPLED", manifest["suite"])
                self.assertEqual("raw_composite_objective", manifest["objective_scale"])
                self.assertEqual(identity, manifest["dataset"])
                self.assertEqual(budget, manifest["max_evaluations"])
                self.assertEqual("sampled", worker.call_args.args[0]["suite"])
                self.assertEqual(budget, worker.call_args.args[0]["max_evaluations"])
                dataset.assert_called_once_with(dimension)

    def test_sampled_dataset_validation_and_hash_lock_resumption(self):
        path = self.temp_path / "dataset_manifest.json"
        path.write_text('{"dataset": "original"}')
        sampled = types.ModuleType("src.problem_template.sampled_benchmark")
        sampled.DATA_MANIFEST = path
        sampled.load_sampled_problems = Mock(return_value=[GENE] * 30)
        with patch.dict(sys.modules, {sampled.__name__: sampled}):
            self.run_fake(suite="sampled")
            manifest = json.loads((self.output / "manifest.json").read_text())
            self.assertEqual(str(path.resolve()), manifest["dataset"]["manifest_path"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), manifest["dataset"]["manifest_sha256"])
            self.run_fake(suite="sampled", resume=True)
            sampled.load_sampled_problems.assert_called_with(10)
            path.write_text('{"dataset": "changed"}')
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                self.run_fake(suite="sampled", resume=True)
            sampled.load_sampled_problems.side_effect = ValueError("sampled data hash mismatch")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                self.run_fake(suite="sampled", resume=True)

    def test_worker_dispatches_suite_loader_domain_and_preserves_objective(self):
        numpy = types.ModuleType("numpy")
        numpy.random = types.SimpleNamespace(seed=Mock())
        framework = types.ModuleType("src.solver_template.EA_self_adaptive_framework")
        framework.Solver = Mock()
        framework.Solver.return_value.optimize.return_value = (123.45, 40, 300.0)
        sampled = types.ModuleType("src.problem_template.sampled_benchmark")
        sampled.SampledBenchmark = Mock()
        cec = types.ModuleType("src.problem_template.benchmark")
        cec.cec14_benchmark = Mock()
        modules = {module.__name__: module for module in (numpy, framework, sampled, cec)}
        for suite, expected_loader, other_loader, bounds in (
                ("sampled", sampled.SampledBenchmark, cec.cec14_benchmark, (-5, 5)),
                ("cec2014", cec.cec14_benchmark, sampled.SampledBenchmark, (-100, 100))):
            with self.subTest(suite=suite), patch.dict(sys.modules, modules):
                expected_loader.reset_mock()
                other_loader.reset_mock()
                framework.Solver.reset_mock()
                task = dict(solver_id=1, round=1, gene=GENE, function_id=4, run_id=1,
                            dimension=10, max_evaluations=40, seed=120, suite=suite)
                result = benchmark._run_benchmark_task(task)
                expected_loader.assert_called_once_with(10, 4)
                other_loader.assert_not_called()
                framework.Solver.assert_called_once_with(GENE, 10, *bounds, max_evaluations=40)
                self.assertEqual(123.45, result["objective"])
                self.assertEqual(40, result["evaluations"])

    def test_failure_preserves_completed_tasks_and_resume_only_runs_missing(self):
        seen = []

        def fail_second(task):
            seen.append(benchmark._record_key(task))
            if len(seen) == 2:
                raise RuntimeError("failed run")
            return fake_run(task)

        with patch.object(benchmark, "_run_benchmark_task", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "failed run"):
                benchmark.run_team_benchmark(self.experiment, self.output, function_ids=[1],
                                             runs=2, workers=1, max_evaluations=40)
        partial = json.loads((self.output / "records.json").read_text())
        self.assertEqual(1, len(partial))
        self.assertFalse(json.loads((self.output / "summary.json").read_text())["complete"])
        seen.clear()

        def collect(task):
            seen.append(benchmark._record_key(task))
            return fake_run(task)

        with patch.object(benchmark, "_run_benchmark_task", side_effect=collect):
            benchmark.run_team_benchmark(self.experiment, self.output, function_ids=[1],
                                         runs=2, workers=1, max_evaluations=40, resume=True)
        self.assertEqual(3, len(seen))
        self.assertNotIn((1, 1, 1), seen)
        self.assertEqual(4, len(json.loads((self.output / "records.json").read_text())))

    def test_partial_final_journal_write_is_recovered(self):
        self.run_fake()
        journal = self.output / "results.jsonl"
        committed = journal.read_bytes()
        with journal.open("ab") as handle:
            handle.write(b'{"solver_id":')
        self.run_fake(resume=True)
        self.assertEqual(committed, journal.read_bytes())

    def test_committed_journal_corruption_is_rejected(self):
        self.run_fake()
        journal = self.output / "results.jsonl"
        committed = journal.read_bytes()
        for corrupt in (b"invalid\n", committed.splitlines(keepends=True)[0]):
            with self.subTest(corrupt=corrupt):
                journal.write_bytes(committed + corrupt)
                with self.assertRaises(ValueError):
                    self.run_fake(resume=True)

    def test_invalid_worker_results_never_become_successful_scores(self):
        for changes in ({"objective": float("nan")}, {"objective": float("inf")},
                        {"seconds": -1}, {"evaluations": 39}, {"seed": 0}):
            with self.subTest(changes=changes):
                output = self.temp_path / f"invalid_{len(list(self.temp_path.iterdir()))}"

                def invalid(task):
                    return dict(fake_run(task), **changes)

                with patch.object(benchmark, "_run_benchmark_task", side_effect=invalid):
                    with self.assertRaises(ValueError):
                        benchmark.run_team_benchmark(self.experiment, output, function_ids=[1],
                                                     runs=1, workers=1, max_evaluations=40)
                self.assertEqual([], json.loads((output / "records.json").read_text()))
                self.assertFalse(json.loads((output / "summary.json").read_text())["complete"])

    def test_modified_source_and_nonempty_destination_are_rejected(self):
        self.run_fake()
        self.source.write_text(self.source.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            self.run_fake(resume=True)
        other = self.temp_path / "nonempty"
        other.mkdir()
        (other / "keep.txt").write_text("keep me")
        with self.assertRaises(FileExistsError):
            benchmark.run_team_benchmark(self.experiment, other, workers=1)
        self.assertEqual("keep me", (other / "keep.txt").read_text())

    def test_legacy_export_keeps_function_and_run_order(self):
        self.output.mkdir()
        manifest = {"team": [{"solver_id": 1, "round": 1}], "function_ids": list(range(1, 31)),
                    "runs": 30, "dimension": 10, "expected_tasks": 900}
        records = [dict(solver_id=1, round=1, function_id=f, run_id=r, seed=f * 30 + r,
                        objective=float(f * 100 + r), evaluations=40, seconds=0.0)
                   for f in range(30, 0, -1) for r in range(30, 0, -1)]
        for suite, prefix in (("CEC2014", "benchmark"), ("SAMPLED", "rand_gen_prob")):
            with self.subTest(suite=suite):
                manifest["suite"] = suite
                benchmark._publish_snapshots(self.output, manifest, records)
                target = self.output / f"{prefix}_adv_1_result_no_archive_10D.pickle"
                with target.open("rb") as handle:
                    matrix = pickle.load(handle)
                self.assertEqual((30, 30), (len(matrix), len(matrix[0])))
                self.assertEqual(101.0, matrix[0][0])
                self.assertEqual(3030.0, matrix[-1][-1])

    def test_invalid_run_options_fail_before_creating_output(self):
        for invalid in ({"workers": 0}, {"runs": 0}, {"dimension": 2},
                        {"seed": -1}, {"seed": True}, {"max_evaluations": 0},
                        {"function_ids": [1, 1]}, {"function_ids": []},
                        {"suite": "unknown"}, {"suite": "sampled", "dimension": 50}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.run_fake(**invalid)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
