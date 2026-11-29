"""Failed evaluations must never become selectable performance measurements."""

import io
import math
import pickle
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.evaluators.evaluator import EvaluationError, Evaluator, _evaluation_worker_task
from src.solver_template.EA_self_adaptive_framework import evaluate as evaluate_objective
from src.solver_template.MOEAD_framework import MOEADSolver


PUBLIC_METHODS = (
    'evaluate_solver',
    'evaluate_problem',
    'evaluate_solver_population',
    'evaluate_problem_population',
)
VALID_RESULT = (4.0, 100.0, 0.1)


def unscored_chromosome():
    return SimpleNamespace(fitness=None, raw_fitness=[], eval_times=[])


class PublicEvaluationFailureRegressions(unittest.TestCase):
    def setUp(self):
        self.evaluator = Evaluator(
            {
                'solver': {'repeat': 2},
                'problem': {'repeat': 2},
                'use_parallel': False,
                'n_workers': 1,
                'max_retries': 2,
                'seed': 42,
            },
            seed_ctrl=None,
        )
        self.evaluator.current_solver = object()
        self.evaluator.current_problem = object()
        self.addCleanup(self.evaluator.close)

    def evaluate(self, method, chromosomes, results):
        argument = chromosomes if method.endswith('_population') else chromosomes[0]
        with (
            patch.object(self.evaluator, '_execute_evaluation', return_value=results),
            redirect_stdout(io.StringIO()),
        ):
            return getattr(self.evaluator, method)(argument)

    def assert_unscored(self, chromosomes):
        for chromosome in chromosomes:
            self.assertIsNone(chromosome.fitness)
            self.assertEqual(chromosome.raw_fitness, [])
            self.assertEqual(chromosome.eval_times, [])

    def assert_rejected(self, method, results):
        chromosome = unscored_chromosome()
        with self.assertRaises(EvaluationError):
            self.evaluate(method, [chromosome], results)
        self.assert_unscored([chromosome])

    def test_every_result_field_rejects_nonfinite_values_in_either_repeat(self):
        for method in PUBLIC_METHODS:
            for field in range(3):
                for value in (float('nan'), float('inf'), -float('inf')):
                    for repeat_index in range(2):
                        with self.subTest(
                            method=method, field=field, value=value, repeat=repeat_index
                        ):
                            invalid = list(VALID_RESULT)
                            invalid[field] = value
                            results = [VALID_RESULT, VALID_RESULT]
                            results[repeat_index] = tuple(invalid)
                            self.assert_rejected(method, results)

    def test_mixed_and_all_failed_repeats_are_not_dropped_or_scored(self):
        failed = (float('inf'), float('inf'), 0.0)
        for method in PUBLIC_METHODS:
            for results in (
                [VALID_RESULT, failed],
                [failed, VALID_RESULT],
                [failed, failed],
            ):
                with self.subTest(method=method, results=results):
                    self.assert_rejected(method, results)

    def test_missing_and_extra_results_are_rejected(self):
        for method in PUBLIC_METHODS:
            for results in ([], [VALID_RESULT], [VALID_RESULT] * 3):
                with self.subTest(method=method, count=len(results)):
                    self.assert_rejected(method, results)

    def test_malformed_batches_and_result_triples_raise_evaluation_error(self):
        malformed = (
            None,
            [VALID_RESULT, None],
            [VALID_RESULT, (4.0, 100.0)],
            [VALID_RESULT, (4.0, 100.0, 0.1, 'extra')],
            [VALID_RESULT, 'not a result'],
            [VALID_RESULT, (None, 100.0, 0.1)],
            [VALID_RESULT, (4.0, 'not a number', 0.1)],
            [VALID_RESULT, (4.0, 100.0, None)],
        )
        for method in PUBLIC_METHODS:
            for results in malformed:
                with self.subTest(method=method, results=results):
                    self.assert_rejected(method, results)

    def test_population_failure_does_not_commit_an_earlier_valid_candidate(self):
        for method in ('evaluate_solver_population', 'evaluate_problem_population'):
            with self.subTest(method=method):
                chromosomes = [unscored_chromosome(), unscored_chromosome()]
                results = [VALID_RESULT] * 3 + [(float('nan'), 100.0, 0.1)]
                with self.assertRaises(EvaluationError):
                    self.evaluate(method, chromosomes, results)
                self.assert_unscored(chromosomes)

    def test_problem_nonfinite_final_score_is_rejected_before_assignment(self):
        results = [(1e308, 1e-308, 0.1), (1e308, 1e-308, 0.2)]
        for method in ('evaluate_problem', 'evaluate_problem_population'):
            with self.subTest(method=method):
                self.assert_rejected(method, results)

    def test_population_final_score_failure_is_atomic(self):
        chromosomes = [unscored_chromosome(), unscored_chromosome()]
        results = [VALID_RESULT, VALID_RESULT, (1e308, 1e-308, 0.1), (1e308, 1e-308, 0.2)]
        with self.assertRaises(EvaluationError):
            self.evaluate('evaluate_problem_population', chromosomes, results)
        self.assert_unscored(chromosomes)

    def test_invalid_cached_fitness_is_rejected_before_evaluation(self):
        for method in ('evaluate_solver_population', 'evaluate_problem_population'):
            for fitness in (float('nan'), float('inf'), -float('inf'), '0.0'):
                with self.subTest(method=method, fitness=fitness):
                    chromosome = SimpleNamespace(
                        fitness=fitness, raw_fitness=[1.0], eval_times=[0.1]
                    )
                    with patch.object(self.evaluator, '_execute_evaluation') as execute:
                        with self.assertRaises(EvaluationError):
                            getattr(self.evaluator, method)([chromosome])
                        execute.assert_not_called()
                    self.assertEqual(chromosome.raw_fitness, [1.0])
                    self.assertEqual(chromosome.eval_times, [0.1])

    def test_finite_zero_fitness_remains_cached(self):
        for method in ('evaluate_solver_population', 'evaluate_problem_population'):
            with self.subTest(method=method):
                chromosome = SimpleNamespace(
                    fitness=0.0, raw_fitness=[0.0], eval_times=[0.1]
                )
                with patch.object(self.evaluator, '_execute_evaluation') as execute:
                    getattr(self.evaluator, method)([chromosome])
                    execute.assert_not_called()
                self.assertEqual(chromosome.fitness, 0.0)
                self.assertEqual(chromosome.raw_fitness, [0.0])
                self.assertEqual(chromosome.eval_times, [0.1])

    def test_invalid_repeat_count_is_rejected_before_evaluation(self):
        for method in PUBLIC_METHODS:
            kind = 'problem' if method.startswith('evaluate_problem') else 'solver'
            for repeat in (0, -1, 1.5, '2'):
                with self.subTest(method=method, repeat=repeat):
                    self.evaluator.config[kind]['repeat'] = repeat
                    chromosome = unscored_chromosome()
                    argument = [chromosome] if method.endswith('_population') else chromosome
                    with patch.object(self.evaluator, '_execute_evaluation') as execute:
                        with self.assertRaises(EvaluationError):
                            getattr(self.evaluator, method)(argument)
                        execute.assert_not_called()
                    self.assert_unscored([chromosome])

    def test_near_float_maximum_means_and_cancellation_remain_finite(self):
        largest = sys.float_info.max
        cases = (
            ('solver', [largest, largest], largest),
            ('problem', [largest, largest], 1.0),
            ('solver', [largest, -largest], 0.0),
            ('problem', [largest, -largest], 0.0),
        )
        for kind, objectives, expected in cases:
            results = [(value, largest, 0.1) for value in objectives]
            for suffix in ('', '_population'):
                method = f'evaluate_{kind}{suffix}'
                with self.subTest(method=method, objectives=objectives):
                    chromosome = unscored_chromosome()
                    returned = self.evaluate(method, [chromosome], results)
                    score = chromosome.fitness if suffix else returned
                    self.assertTrue(math.isfinite(score))
                    self.assertEqual(score, expected)
                    self.assertEqual(chromosome.raw_fitness, objectives)

    def test_valid_scalar_and_population_scores_keep_existing_contract(self):
        cases = (
            ('solver', [(4.0, 100.0, 0.1), (8.0, 1000.0, 0.2)], 6.0),
            ('problem', [(4.0, 20.0, 0.1), (6.0, 100.0, 0.2)], 0.05),
            ('problem', [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)], 0.0),
        )
        for kind, results, expected in cases:
            for suffix in ('', '_population'):
                method = f'evaluate_{kind}{suffix}'
                with self.subTest(method=method, results=results):
                    chromosome = unscored_chromosome()
                    returned = self.evaluate(method, [chromosome], results)
                    score = chromosome.fitness if suffix else returned
                    self.assertAlmostEqual(score, expected)
                    self.assertEqual(chromosome.raw_fitness, [row[0] for row in results])
                    self.assertEqual(chromosome.eval_times, [row[2] for row in results])


class WorkerEvaluationFailureRegressions(unittest.TestCase):
    def setUp(self):
        self.solver_chromosome = SimpleNamespace(
            solver_template='ga', get_parsed_gene=Mock(return_value=[1] * 11)
        )
        self.problem_chromosome = SimpleNamespace(
            get_parsed_gene=Mock(return_value=[]),
            get_problem_dimensions=Mock(return_value=(5, 10, -5.0, 5.0)),
        )

    def evaluate_worker(self, optimize, max_retries):
        solver = SimpleNamespace(optimize=optimize)
        with (
            patch('src.evaluators.evaluator.Com_Problem_Numba'),
            patch('src.evaluators.evaluator.Solver', return_value=solver),
            patch('src.evaluators.evaluator.time.sleep'),
            redirect_stdout(io.StringIO()),
        ):
            return _evaluation_worker_task(
                self.solver_chromosome, self.problem_chromosome, max_retries
            )

    def test_nonfinite_worker_objective_or_maximum_is_retried(self):
        for field in (0, 2):
            for value in (float('nan'), float('inf'), -float('inf')):
                with self.subTest(field=field, value=value):
                    invalid = [4.0, 100, 100.0]
                    invalid[field] = value
                    optimize = Mock(side_effect=[tuple(invalid), (4.0, 100, 100.0)])
                    result = self.evaluate_worker(optimize, max_retries=2)
                    self.assertEqual(optimize.call_count, 2)
                    self.assertEqual(result[:2], (4.0, 100.0))
                    self.assertTrue(math.isfinite(result[2]))

    def test_worker_exception_is_retried_then_can_succeed(self):
        optimize = Mock(side_effect=[ValueError('temporary failure'), (4.0, 100, 100.0)])
        result = self.evaluate_worker(optimize, max_retries=2)
        self.assertEqual(optimize.call_count, 2)
        self.assertEqual(result[:2], (4.0, 100.0))

    def test_exhausted_nonfinite_results_raise_instead_of_returning_sentinel(self):
        optimize = Mock(return_value=(float('nan'), 100, 100.0))
        with self.assertRaises(EvaluationError):
            self.evaluate_worker(optimize, max_retries=3)
        self.assertEqual(optimize.call_count, 3)

    def test_exhausted_worker_exceptions_raise_picklable_evaluation_error(self):
        optimize = Mock(side_effect=ValueError('persistent failure'))
        with self.assertRaises(EvaluationError) as caught:
            self.evaluate_worker(optimize, max_retries=3)
        self.assertEqual(optimize.call_count, 3)
        self.assertIsInstance(caught.exception, RuntimeError)
        restored = pickle.loads(pickle.dumps(caught.exception))
        self.assertIsInstance(restored, EvaluationError)
        self.assertEqual(str(restored), str(caught.exception))


class InnerEvaluationFailureRegressions(unittest.TestCase):
    def test_scalar_inner_evaluation_rejects_nonfinite_objectives(self):
        for objective in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(objective=objective):
                problem = SimpleNamespace(test=Mock(return_value=objective))
                with self.assertRaises(ValueError):
                    evaluate_objective([1.0, 2.0, 9.0, 9.0], problem, 2)
                problem.test.assert_called_once_with([1.0, 2.0])

        problem = SimpleNamespace(test=Mock(return_value=4.0))
        self.assertEqual(evaluate_objective([1.0, 2.0, 9.0, 9.0], problem, 2), 4.0)

    def test_moead_rejects_nonfinite_values_before_updating_state(self):
        for field in ('objective', 'constraint_violation'):
            for invalid in (float('nan'), float('inf'), -float('inf')):
                with self.subTest(field=field, value=invalid):
                    solver = MOEADSolver.__new__(MOEADSolver)
                    original_ideal = [1.0, 2.0]
                    solver.ideal_point = original_ideal
                    solver.evaluation = 7
                    original_objectives = [9.0, 8.0]
                    individual = SimpleNamespace(
                        gene=[0.2, 0.8], objectives=original_objectives, cv=0.5
                    )
                    objectives = [invalid, 1.0] if field == 'objective' else [2.0, 1.0]
                    cv = invalid if field == 'constraint_violation' else 0.0
                    problem = SimpleNamespace(test=Mock(return_value=(objectives, cv)))

                    with self.assertRaises(ValueError):
                        solver._evaluate_individual(individual, problem)

                    self.assertIs(individual.objectives, original_objectives)
                    self.assertEqual(individual.objectives, [9.0, 8.0])
                    self.assertEqual(individual.cv, 0.5)
                    self.assertEqual(individual.gene, [0.2, 0.8])
                    self.assertIs(solver.ideal_point, original_ideal)
                    self.assertEqual(solver.ideal_point, [1.0, 2.0])
                    self.assertEqual(solver.evaluation, 7)


if __name__ == '__main__':
    unittest.main()
