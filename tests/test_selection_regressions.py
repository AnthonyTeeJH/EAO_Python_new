"""Focused outer-selection regressions and evaluation score contracts."""

import copy
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.evaluators.evaluator import Evaluator
from src.generators.problem_generator import ProblemGenerator
from src.generators.solver_generator import SolverGenerator


class OuterSelectionRegressionTests(unittest.TestCase):
    def assert_evolution(self, generator_class, parent_scores, child_scores, expected):
        maximize = generator_class is ProblemGenerator
        module = generator_class.__module__
        evaluation_method = (
            'evaluate_problem_population' if maximize else 'evaluate_solver_population'
        )
        parents = [
            SimpleNamespace(name=f'parent_{i}', fitness=score)
            for i, score in enumerate(parent_scores)
        ]
        children = [
            SimpleNamespace(name=f'child_{i}', fitness=None)
            for i in range(len(child_scores))
        ]
        scores = {child.name: score for child, score in zip(children, child_scores)}

        def evaluate(candidates):
            for candidate in candidates:
                if candidate.fitness is None:
                    candidate.fitness = scores[candidate.name]

        evaluate_population = Mock(side_effect=evaluate)
        evaluator = SimpleNamespace(**{evaluation_method: evaluate_population})
        generator = generator_class({'pop_size': 2}, evaluator, Mock())
        generator.population = parents
        choose_best = max if maximize else min
        generator.best_solution = copy.deepcopy(
            choose_best(parents, key=lambda candidate: candidate.fitness)
        )

        with (
            patch(f'{module}.select_parents', return_value=[tuple(parents)]),
            patch(f'{module}.crossover', return_value=tuple(children)),
            patch(f'{module}.mutate'),
        ):
            generator.evolve()

        self.assertEqual([candidate.name for candidate in generator.population], expected)
        evaluate_population.assert_called_once()
        return generator

    def test_solver_equal_fitness_keeps_offspring(self):
        generator = self.assert_evolution(
            SolverGenerator, [5.0, 5.0], [5.0, 5.0], ['child_0', 'child_1']
        )
        self.assertIn(generator.best_solution.name, {'child_0', 'child_1'})

    def test_problem_equal_fitness_keeps_offspring(self):
        generator = self.assert_evolution(
            ProblemGenerator, [5.0, 5.0], [5.0, 5.0], ['child_0', 'child_1']
        )
        self.assertIn(generator.best_solution.name, {'child_0', 'child_1'})

    def test_solver_fitness_priority_and_offspring_tie_at_cutoff(self):
        generator = self.assert_evolution(
            SolverGenerator, [1.0, 2.0], [2.0, 3.0], ['parent_0', 'child_0']
        )
        self.assertEqual(generator.best_solution.name, 'parent_0')

    def test_problem_fitness_priority_and_offspring_tie_at_cutoff(self):
        generator = self.assert_evolution(
            ProblemGenerator, [9.0, 8.0], [8.0, 7.0], ['parent_0', 'child_0']
        )
        self.assertEqual(generator.best_solution.name, 'parent_0')


class EvaluatorScoreContractTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = Evaluator(
            {
                'solver': {'repeat': 2},
                'problem': {'repeat': 2},
                'use_parallel': False,
                'n_workers': 1,
                'max_retries': 1,
                'seed': 42,
            },
            seed_ctrl=None,
        )
        self.evaluator.current_problem = object()
        self.evaluator.current_solver = object()
        self.addCleanup(self.evaluator.close)

    def test_problem_scores_use_each_problems_observed_maximum(self):
        first = SimpleNamespace(fitness=None)
        second = SimpleNamespace(fitness=None)
        results = [
            (4.0, 100.0, 0.1),
            (4.0, 100.0, 0.2),
            (3.0, 10.0, 0.3),
            (3.0, 10.0, 0.4),
        ]

        with (
            patch.object(self.evaluator, '_execute_evaluation', return_value=results),
            redirect_stdout(io.StringIO()),
        ):
            self.evaluator.evaluate_problem_population([first, second])

        self.assertAlmostEqual(first.fitness, 0.04)
        self.assertAlmostEqual(second.fitness, 0.3)
        self.assertGreater(second.fitness, first.fitness)
        self.assertEqual(first.raw_fitness, [4.0, 4.0])
        self.assertEqual(second.raw_fitness, [3.0, 3.0])

    def test_problem_score_uses_maximum_across_repeats(self):
        problem = SimpleNamespace(fitness=None)
        results = [(4.0, 20.0, 0.1), (6.0, 100.0, 0.2)]

        with (
            patch.object(self.evaluator, '_execute_evaluation', return_value=results),
            redirect_stdout(io.StringIO()),
        ):
            self.evaluator.evaluate_problem_population([problem])

        self.assertAlmostEqual(problem.fitness, 0.05)
        self.assertEqual(problem.raw_fitness, [4.0, 6.0])
        self.assertEqual(problem.eval_times, [0.1, 0.2])

    def test_solver_score_is_raw_mean_objective(self):
        solver = SimpleNamespace(fitness=None)
        results = [(4.0, 100.0, 0.1), (8.0, 1000.0, 0.2)]

        with (
            patch.object(self.evaluator, '_execute_evaluation', return_value=results),
            redirect_stdout(io.StringIO()),
        ):
            self.evaluator.evaluate_solver_population([solver])

        self.assertAlmostEqual(solver.fitness, 6.0)
        self.assertEqual(solver.raw_fitness, [4.0, 8.0])
        self.assertEqual(solver.eval_times, [0.1, 0.2])


if __name__ == '__main__':
    unittest.main()
