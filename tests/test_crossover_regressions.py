"""Behavioral checks for parent inheritance in outer and inner crossovers."""

import itertools
import math
import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.models.cmop_problem_chromosome import CMOPProblemChromosome
from src.models.moead_solver_chromosome import MOEADSolverChromosome
from src.models.problem_chromosome import DIM, SEL_NUM, ProblemChromosome
from src.models.solver_chromosome import SolverChromosome
from src.solver_template.chromosome import ESChromosome
from src.solver_template.EA_self_adaptive_framework import Solver
from src.solver_template.MOEAD_framework import MOEADSolver
from src.solver_template.xover_operators import (
    n_points_xover,
    one_point_xover,
    simple_xover,
    single_arithmetic_xover,
    two_points_xover,
    uniform_xover,
    whole_arithmetic_xover,
)


OUTER_CASES = (
    (
        ProblemChromosome,
        [0, 1, 2, 3, 4] + [-2.0] * (SEL_NUM * DIM) + [-1.0] * SEL_NUM,
        [6, 5, 4, 3, 2] + [2.0] * (SEL_NUM * DIM) + [1.0] * SEL_NUM,
        SEL_NUM,
    ),
    (
        SolverChromosome,
        [0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [2, 4, 2, 2, 6, 6, 6, 3, 3, 5, 5],
        11,
    ),
    (
        CMOPProblemChromosome,
        [0, 1, 2, 5.0, 0.2, 0.9, 0.1, 0.1],
        [1, 3, 5, 25.0, 0.8, 1.3, 0.5, 0.4],
        3,
    ),
    (
        MOEADSolverChromosome,
        [0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0],
        [2, 2, 2, 2, 5, 3, 6, 6, 6, 5, 5, 2],
        12,
    ),
)

INNER_CROSSOVERS = (
    whole_arithmetic_xover,
    single_arithmetic_xover,
    simple_xover,
    uniform_xover,
    n_points_xover,
    two_points_xover,
    one_point_xover,
)


class CrossoverRegressions(unittest.TestCase):
    def setUp(self):
        self.random_state = random.getstate()
        random.seed(2026)

    def tearDown(self):
        random.setstate(self.random_state)

    def outer_parents(self, chromosome_class, first_gene, second_gene):
        parents = chromosome_class({}), chromosome_class({})
        for index, (parent, gene) in enumerate(zip(parents, (first_gene, second_gene))):
            parent.gene = list(gene)
            parent.fitness = 10.0 + index
            parent.raw_fitness = [20.0 + index]
            parent.eval_times = [0.25 + index]
        return parents

    def assert_fresh_outer_children(self, parents, children, first_gene, second_gene):
        first, second = parents
        self.assertEqual(first.gene, first_gene)
        self.assertEqual(second.gene, second_gene)
        self.assertEqual(len({item.id for item in parents + children}), 4)
        self.assertIsNot(children[0].gene, children[1].gene)
        for child in children:
            self.assertIsNone(child.fitness)
            self.assertEqual(child.raw_fitness, [])
            self.assertEqual(child.eval_times, [])
            for parent in parents:
                self.assertIsNot(child, parent)
                self.assertIsNot(child.gene, parent.gene)
                self.assertIsNot(child.raw_fitness, parent.raw_fitness)
                self.assertIsNot(child.eval_times, parent.eval_times)
        for index, parent in enumerate(parents):
            self.assertEqual(parent.fitness, 10.0 + index)
            self.assertEqual(parent.raw_fitness, [20.0 + index])
            self.assertEqual(parent.eval_times, [0.25 + index])

    def test_outer_zero_rate_returns_independent_unscored_parent_copies(self):
        for chromosome_class, first_gene, second_gene, _ in OUTER_CASES:
            # The third case exercises an exact-zero gate draw, followed by
            # draws that would exchange genes if a zero rate wrongly crossed.
            for draw_case in ("ordinary", "all_zero", "zero_boundary"):
                with self.subTest(chromosome=chromosome_class.__name__, draws=draw_case):
                    parents = self.outer_parents(chromosome_class, first_gene, second_gene)
                    draws = (
                        itertools.repeat(0.75) if draw_case == "ordinary" else
                        itertools.repeat(0.0) if draw_case == "all_zero" else
                        itertools.chain([0.0], itertools.repeat(0.75))
                    )
                    with patch("random.random", side_effect=draws):
                        children = parents[0].crossover(parents[1], {"crossover_rate": 0.0})
                    self.assertEqual(children[0].gene, first_gene)
                    self.assertEqual(children[1].gene, second_gene)
                    self.assert_fresh_outer_children(parents, children, first_gene, second_gene)

    def test_outer_full_rate_inherits_valid_genes(self):
        alpha = 0.8
        for chromosome_class, first_gene, second_gene, discrete_count in OUTER_CASES:
            with self.subTest(chromosome=chromosome_class.__name__):
                parents = self.outer_parents(chromosome_class, first_gene, second_gene)
                with patch("random.random", return_value=0.75):
                    children = parents[0].crossover(
                        parents[1], {"crossover_rate": 1.0, "xover_alpha": alpha}
                    )
                for index, (first, second) in enumerate(zip(first_gene, second_gene)):
                    actual = sorted(child.gene[index] for child in children)
                    if index < discrete_count or chromosome_class is ProblemChromosome:
                        # SOP's 0.75 coordinate draw retains the respective
                        # parent; CMOP still always blends continuous genes.
                        self.assertEqual(actual, sorted((first, second)))
                    else:
                        expected = sorted((
                            alpha * first + (1 - alpha) * second,
                            alpha * second + (1 - alpha) * first,
                        ))
                        for value, target in zip(actual, expected):
                            self.assertAlmostEqual(value, target)
                for child in children:
                    self.assertEqual(child.gene, child.get_parsed_gene())
                self.assert_fresh_outer_children(parents, children, first_gene, second_gene)

    def test_problem_blocks_cross_independently_and_skipped_blocks_inherit(self):
        chromosome_class, first_gene, second_gene, _ = OUTER_CASES[0]
        blocks = (slice(0, SEL_NUM), slice(SEL_NUM, -SEL_NUM), slice(-SEL_NUM, None))
        block_lengths = (SEL_NUM, SEL_NUM * DIM, SEL_NUM)
        alpha = 0.8
        for selected in itertools.product((False, True), repeat=3):
            with self.subTest(selected_blocks=selected):
                parents = self.outer_parents(chromosome_class, first_gene, second_gene)
                draws = []
                for block_index, enabled in enumerate(selected):
                    draws.append(0.25 if enabled else 0.75)
                    if enabled:
                        # Exchange IDs; alternate mixing and retaining the
                        # respective parent within each continuous block.
                        draws.extend(
                            0.25 if block_index == 0 or index % 2 == 0 else 0.75
                            for index in range(block_lengths[block_index])
                        )
                with patch("random.random", side_effect=draws):
                    children = parents[0].crossover(
                        parents[1], {"crossover_rate": 0.5, "xover_alpha": alpha}
                    )
                for block_index, block in enumerate(blocks):
                    first_values, second_values = first_gene[block], second_gene[block]
                    if not selected[block_index]:
                        self.assertEqual(children[0].gene[block], first_values)
                        self.assertEqual(children[1].gene[block], second_values)
                    elif block_index == 0:
                        self.assertEqual(children[0].gene[block], second_values)
                        self.assertEqual(children[1].gene[block], first_values)
                    else:
                        for index, (first, second) in enumerate(zip(first_values, second_values)):
                            expected_first = alpha * first + (1 - alpha) * second if index % 2 == 0 else first
                            expected_second = alpha * second + (1 - alpha) * first if index % 2 == 0 else second
                            self.assertAlmostEqual(
                                children[0].gene[block][index], expected_first
                            )
                            self.assertAlmostEqual(
                                children[1].gene[block][index], expected_second
                            )
                self.assert_fresh_outer_children(parents, children, first_gene, second_gene)

    def test_problem_coordinate_mix_gate_includes_one_half(self):
        chromosome_class, first_gene, second_gene, _ = OUTER_CASES[0]
        for draw in (0.25, 0.5):
            with self.subTest(coordinate_draw=draw):
                parents = self.outer_parents(chromosome_class, first_gene, second_gene)
                with patch("random.random", return_value=draw):
                    children = parents[0].crossover(
                        parents[1], {"crossover_rate": 1.0, "xover_alpha": 0.8}
                    )
                for index in range(SEL_NUM, len(first_gene)):
                    self.assertAlmostEqual(
                        children[0].gene[index], 0.8 * first_gene[index] + 0.2 * second_gene[index]
                    )
                    self.assertAlmostEqual(
                        children[1].gene[index], 0.8 * second_gene[index] + 0.2 * first_gene[index]
                    )
                self.assert_fresh_outer_children(parents, children, first_gene, second_gene)

    def inner_parents(self, dimension=4):
        parents = ESChromosome(dimension, -5, 5), ESChromosome(dimension, -5, 5)
        parents[0].gene = [-2.0] * dimension + [0.5] * dimension
        parents[1].gene = [2.0] * dimension + [1.5] * dimension
        parents[0].fitness, parents[1].fitness = 10.0, 11.0
        return parents

    def assert_fresh_inner_children(self, parents, children, original_genes):
        for parent, original in zip(parents, original_genes):
            self.assertEqual(parent.gene, original)
        self.assertEqual([parent.fitness for parent in parents], [10.0, 11.0])
        self.assertIsNot(children[0].gene, children[1].gene)
        for child in children:
            self.assertTrue(math.isinf(child.fitness))
            self.assertEqual(len(child.gene), len(original_genes[0]))
            self.assertEqual((child.dim, child.lb, child.ub), (parents[0].dim, -5, 5))
            for parent in parents:
                self.assertIsNot(child, parent)
                self.assertIsNot(child.gene, parent.gene)

    def test_inner_zero_rate_copies_both_coordinate_and_step_size_genes(self):
        for crossover in INNER_CROSSOVERS:
            for draw_case in ("ordinary", "all_zero", "zero_boundary"):
                with self.subTest(operator=crossover.__name__, draws=draw_case):
                    parents = self.inner_parents()
                    original_genes = tuple(parent.gene[:] for parent in parents)
                    draws = (
                        itertools.repeat(0.75) if draw_case == "ordinary" else
                        itertools.repeat(0.0) if draw_case == "all_zero" else
                        itertools.chain([0.0], itertools.repeat(0.75))
                    )
                    with patch("random.random", side_effect=draws):
                        # Uniform crossover receives the same five arguments
                        # as the other operators in the active solver dispatch.
                        children = crossover(parents[0], parents[1], 0.0, 4, 0.8)
                    self.assertEqual(children[0].gene, original_genes[0])
                    self.assertEqual(children[1].gene, original_genes[1])
                    self.assert_fresh_inner_children(parents, children, original_genes)

    def test_inner_full_rate_preserves_length_and_inherits_each_coordinate(self):
        arithmetic = (whole_arithmetic_xover, single_arithmetic_xover, simple_xover)
        for crossover in INNER_CROSSOVERS:
            for dimension in (1, 2, 4):
                with self.subTest(operator=crossover.__name__, dimension=dimension):
                    parents = self.inner_parents(dimension)
                    original_genes = tuple(parent.gene[:] for parent in parents)
                    with patch("random.random", return_value=0.25):
                        children = crossover(parents[0], parents[1], 1.0, dimension, 0.8)
                    self.assert_fresh_inner_children(parents, children, original_genes)
                    for index, (first, second) in enumerate(zip(*original_genes)):
                        allowed = [first, second]
                        if crossover in arithmetic:
                            allowed += [0.8 * first + 0.2 * second, 0.8 * second + 0.2 * first]
                        for child in children:
                            self.assertTrue(any(
                                math.isclose(child.gene[index], value, abs_tol=1e-12)
                                for value in allowed
                            ))
                        self.assertAlmostEqual(
                            children[0].gene[index] + children[1].gene[index], first + second
                        )

    def test_point_crossovers_fill_both_blocks_and_keep_full_genes(self):
        cases = (
            (n_points_xover, [-2.0, 2.0, 2.0, 2.0, 0.5, 1.5, 1.5, 1.5]),
            (two_points_xover, [-2.0, 2.0, -2.0, -2.0, 0.5, 1.5, 0.5, 0.5]),
            (one_point_xover, [-2.0, 2.0, 2.0, 2.0, 0.5, 1.5, 1.5, 1.5]),
        )
        for crossover, expected_first in cases:
            with self.subTest(operator=crossover.__name__):
                parents = self.inner_parents()
                original_genes = tuple(parent.gene[:] for parent in parents)
                # Pick each block's first legal cut(s), including a nonempty
                # tail after its final cut. The second block starts at index 4.
                def choose_integer(low, high):
                    return 1 if low < 4 else 5

                with patch("random.random", return_value=0.25), patch(
                    "random.randint", side_effect=choose_integer
                ), patch("random.sample", side_effect=lambda population, count: list(population)[:count]):
                    children = crossover(parents[0], parents[1], 1.0, 4, 0.8)
                self.assertEqual(children[0].gene, expected_first)
                expected_second = [
                    first + second - child
                    for first, second, child in zip(*original_genes, expected_first)
                ]
                self.assertEqual(children[1].gene, expected_second)
                self.assert_fresh_inner_children(parents, children, original_genes)

    def test_moead_zero_rate_copies_parent_and_uniform_cross_inherits_unselected_genes(self):
        solver = MOEADSolver.__new__(MOEADSolver)
        solver.xover_rate = 0.0
        solver.xover_op = 2
        solver.dim = 4
        first = SimpleNamespace(gene=np.array([-2.0, -1.0, 0.0, 1.0]))
        second = SimpleNamespace(gene=np.array([2.0, 1.0, 0.5, -1.0]))
        first_original, second_original = first.gene.copy(), second.gene.copy()

        with patch('random.random', return_value=0.0):
            child = solver._recombine(first, second)
        np.testing.assert_array_equal(child, first_original)
        self.assertFalse(np.shares_memory(child, first.gene))

        solver.xover_rate = 1.0
        with patch('random.random', return_value=0.0), patch(
            'numpy.random.random', return_value=np.array([0.25, 0.75, 0.25, 0.75])
        ):
            child = solver._recombine(first, second)
        np.testing.assert_array_equal(child, [2.0, -1.0, 0.5, 1.0])
        np.testing.assert_array_equal(first.gene, first_original)
        np.testing.assert_array_equal(second.gene, second_original)
        self.assertFalse(np.shares_memory(child, first.gene))
        self.assertFalse(np.shares_memory(child, second.gene))

    def test_disabled_inner_operators_produce_parent_copies(self):
        solver = Solver([0, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1], 2, -5, 5)
        parents = self.inner_parents(2)
        original_genes = tuple(parent.gene[:] for parent in parents)
        solver.pop = list(parents)
        solver.pop_size = 2
        solver.offspring_size = 1
        solver.best_so_far = parents[0]
        solver.parent_select_op = Mock(side_effect=parents)
        solver.xover_op = None
        solver.mutate_op = None
        solver.survival_select_op = lambda parent_pool, offspring_pool: offspring_pool
        problem = SimpleNamespace(test=lambda gene: sum(value * value for value in gene))

        solver.evolve(problem)

        self.assertEqual(solver.evaluation, 2)
        self.assertEqual([child.gene for child in solver.pop], list(original_genes))
        self.assertEqual([parent.fitness for parent in parents], [10.0, 11.0])
        for child, parent in zip(solver.pop, parents):
            self.assertIsNot(child, parent)
            self.assertIsNot(child.gene, parent.gene)


if __name__ == "__main__":
    unittest.main()
