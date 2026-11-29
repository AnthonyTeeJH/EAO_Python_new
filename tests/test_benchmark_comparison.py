import csv
import hashlib
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import ranksums

from src.validation.comparison import (
    DEFAULT_REFERENCE_DIR,
    DEFAULT_SAMPLED_REFERENCE_DIR,
    compare_results,
    get_reference_dir,
    load_reference_results,
)


class BenchmarkComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference_dir = self.root / 'references'
        self.reference_dir.mkdir()
        self.output = self.root / 'comparison'

    def write_reference(self, values, algorithm='test', manifest=False, suite='cec2014'):
        prefix = 'rand_gen_prob_' if suite == 'sampled' else 'benchmark_'
        path = self.reference_dir / f'{prefix}{algorithm}_result_10D.pickle'
        path.write_bytes(pickle.dumps(np.asarray(values).tolist()))
        if manifest:
            (self.reference_dir / 'manifest.json').write_text(json.dumps({'suite': suite, 'files': [{
                'algorithm': algorithm, 'dimension': 10, 'file': path.name,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            }]}), encoding='utf-8')
        return path

    def compare(self, values, benchmark_ids=(1,)):
        return compare_results(values, benchmark_ids, self.reference_dir, 10, self.output)

    def test_selects_whole_best_mean_solver_per_function_for_every_prefix(self):
        baseline = np.full((30, 30), 1.0)
        baseline[1] = 80.0
        baseline[6] = 0.0
        self.write_reference(baseline)
        values = np.array([
            [np.tile([0.0, 100.0], 15), np.full(30, 10.0)],
            [np.full(30, 40.0), np.full(30, 10.0)],
        ])
        report = self.compare(values, (2, 7))
        self.assertEqual([team['team_size'] for team in report['teams']], [1, 2])
        team = report['teams'][1]
        self.assertEqual(team['selected_solver_ids'], [2, 1])
        comparison = team['comparisons']['test']
        self.assertEqual((comparison['wins'], comparison['ties'], comparison['losses']), (1, 0, 1))
        rows = comparison['functions']
        self.assertEqual(rows[0]['team_mean'], 40.0)
        self.assertEqual(rows[0]['team_std'], 0.0)
        self.assertEqual(rows[0]['reference_mean'], 80.0)
        self.assertEqual(rows[1]['selected_solver_id'], 1)
        self.assertEqual(rows[1]['outcome'], '-')
        with (self.output / 'win_tie_loss.csv').open(encoding='utf-8-sig', newline='') as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 2)
        saved = json.loads((self.output / 'comparison.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['method']['std_ddof'], 0)
        self.assertIsNone(saved['method']['multiple_comparison_correction'])
        with (self.output / 'comparison_table.csv').open(encoding='utf-8-sig', newline='') as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual(table[0]['test'], '8.0000e+01 (0.0000e+00) +')
        self.assertEqual(table[0]['Representative solver'], '4.0000e+01 (0.0000e+00) [S2]')
        self.assertEqual(table[1]['test'], '0.0000e+00 (0.0000e+00) -')
        self.assertEqual(table[1]['Representative solver'], '1.0000e+01 (0.0000e+00) [S1]')
        self.assertEqual(table[2], {'Benchmark': '(+/=/-)', 'test': '(1/0/1)', 'Representative solver': ''})
        with (self.output / 'representative_solvers.csv').open(encoding='utf-8-sig', newline='') as stream:
            representatives = list(csv.DictReader(stream))
        self.assertEqual([row['representative_solver_id'] for row in representatives], ['2', '1'])
        self.assertEqual(float(representatives[0]['team_mean']), 40.0)

    def test_same_samples_tie_with_population_standard_deviation(self):
        baseline = np.tile(np.arange(30, dtype=float), (30, 1))
        self.write_reference(baseline)
        report = self.compare(baseline[0][None, None, :])
        row = report['teams'][0]['comparisons']['test']['functions'][0]
        self.assertEqual(row['outcome'], '=')
        self.assertEqual(row['p_value'], 1.0)
        self.assertAlmostEqual(row['team_std'], float(np.std(np.arange(30), ddof=0)))

    def test_shorter_samples_match_legacy_rank_sum_truncation(self):
        baseline = np.zeros((30, 30))
        baseline[0, :3] = 20.0
        self.write_reference(baseline)
        report = self.compare([[[0.0, 0.0, 0.0]]])
        row = report['teams'][0]['comparisons']['test']['functions'][0]
        self.assertEqual(row['samples_tested_per_group'], 3)
        self.assertEqual(row['reference_runs'], 30)
        self.assertEqual(row['reference_mean'], 2.0)
        self.assertEqual(row['p_value'], float(ranksums([0.0] * 3, [20.0] * 3).pvalue))

    def test_verifies_manifest_hash_before_loading(self):
        path = self.write_reference(np.zeros((30, 30)), manifest=True)
        self.assertEqual(load_reference_results(self.reference_dir, 10)['test'].shape, (30, 30))
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'hash'):
            load_reference_results(self.reference_dir, 10)

    def test_rejects_invalid_shapes_nonfinite_values_and_ids(self):
        self.write_reference(np.zeros((30, 30)))
        for values in ([], np.zeros((1, 1, 0)), [[[float('nan')]]], [[[float('inf')]]]):
            with self.subTest(values=str(values)):
                with self.assertRaises(ValueError):
                    self.compare(values)
        for ids in ((), (0,), (31,), (True,), (1, 1)):
            with self.subTest(ids=ids):
                with self.assertRaises(ValueError):
                    self.compare(np.zeros((1, len(ids), 30)), ids)
        self.write_reference(np.zeros((30, 29)))
        with self.assertRaisesRegex(ValueError, '30 finite runs'):
            self.compare(np.zeros((1, 1, 30)))

    def test_missing_dimension_does_not_reuse_another_reference(self):
        self.write_reference(np.zeros((30, 30)))
        with self.assertRaisesRegex(ValueError, '30D'):
            load_reference_results(self.reference_dir, 30)

    def test_bundled_archives_are_finite_verified_30_by_30_arrays(self):
        self.assertEqual(get_reference_dir(), DEFAULT_REFERENCE_DIR)
        self.assertEqual(get_reference_dir('SAMPLED'), DEFAULT_SAMPLED_REFERENCE_DIR)
        for suite in ('cec2014', 'sampled'):
            for dimension in (10, 30):
                references = load_reference_results(None, dimension, suite=suite)
                self.assertEqual(set(references), {'cmaes', 'es', 'JHSolver', 'lshade', 'sga'})
                for values in references.values():
                    self.assertEqual(values.shape, (30, 30))
                    self.assertTrue(np.isfinite(values).all())

    def test_sampled_keeps_raw_objectives_and_uses_its_own_reference_names(self):
        self.write_reference(np.full((30, 30), 1000.0), algorithm='cmaes')
        self.write_reference(np.full((30, 30), 250.0), algorithm='cmaes', suite='sampled')
        report = compare_results(
            [[[250.0] * 30]], [7], self.reference_dir, 10, self.output, suite='sampled',
        )
        self.assertEqual(report['suite'], 'SAMPLED')
        self.assertEqual(report['objective_scale'], 'raw_composite_objective')
        row = report['teams'][0]['comparisons']['cmaes']['functions'][0]
        self.assertEqual((row['team_mean'], row['reference_mean']), (250.0, 250.0))
        self.assertEqual(row['outcome'], '=')
        with (self.output / 'comparison_table.csv').open(encoding='utf-8-sig', newline='') as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual(table[0]['CMA-ES'], '2.5000e+02 (0.0000e+00) =')
        self.assertEqual(table[-1]['CMA-ES'], '(0/1/0)')

    def test_reference_manifest_cannot_silently_mix_problem_suites(self):
        self.write_reference(np.zeros((30, 30)), manifest=True)
        with self.assertRaisesRegex(ValueError, 'manifest belongs to'):
            load_reference_results(self.reference_dir, 10, suite='sampled')
        with self.assertRaisesRegex(ValueError, 'suite must be'):
            get_reference_dir('other')

    def test_full_team_table_uses_fixed_reference_column_order(self):
        for algorithm in ('sga', 'lshade', 'JHSolver', 'es', 'cmaes'):
            self.write_reference(np.full((30, 30), 10.0), algorithm=algorithm)
        self.compare([[[0.0] * 30]])
        with (self.output / 'comparison_table.csv').open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, [
                'Benchmark', 'CMA-ES', 'ES', 'JHSolver', 'L-SHADE', 'SGA', 'Representative solver',
            ])
            table = list(reader)
        self.assertEqual(table[-1]['Benchmark'], '(+/=/-)')
        for label in ('CMA-ES', 'ES', 'JHSolver', 'L-SHADE', 'SGA'):
            self.assertEqual(table[0][label][-1], '+')
            self.assertEqual(table[-1][label], '(1/0/0)')


if __name__ == '__main__':
    unittest.main()
