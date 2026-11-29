"""Deterministic regression checks for fitness-proportionate selection."""

import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.solver_template.parent_select_operators import fps_parent_selection
from src.solver_template.survival_select_operators import fps_survival_selection


def population(*fitness_values):
    return [SimpleNamespace(fitness=fitness) for fitness in fitness_values]


class FitnessProportionateRegressions(unittest.TestCase):
    def selected_weights(self, pool):
        with patch(
            "src.solver_template.parent_select_operators.random.choices",
            return_value=[pool[0]],
        ) as choose:
            fps_parent_selection(pool)
        self.assertIs(choose.call_args.args[0], pool)
        return choose.call_args.args[1]

    def test_positive_fitness_preserves_reciprocal_probabilities(self):
        weights = self.selected_weights(population(1.0, 9.0))
        total = sum(weights)
        self.assertAlmostEqual(weights[0] / total, 0.9)
        self.assertAlmostEqual(weights[1] / total, 0.1)

    def test_fitness_changes_and_replacement_recompute_weights(self):
        pool = population(1.0, 9.0)
        first = self.selected_weights(pool)
        pool[0].fitness, pool[1].fitness = 9.0, 1.0
        changed = self.selected_weights(pool)
        self.assertGreater(first[0], first[1])
        self.assertLess(changed[0], changed[1])

        pool[:] = population(2.0, 8.0, 4.0)
        replacement = self.selected_weights(pool)
        self.assertEqual(len(replacement), 3)
        self.assertGreater(replacement[0], replacement[2])
        self.assertGreater(replacement[2], replacement[1])

        separate = self.selected_weights(population(9.0, 1.0))
        self.assertLess(separate[0], separate[1])

    def test_zero_optima_beat_even_smallest_positive_fitness(self):
        tiny = math.nextafter(0.0, 1.0)
        weights = self.selected_weights(population(0.0, tiny, -0.0, 1.0))
        self.assertGreater(weights[0], weights[1])
        self.assertEqual(weights[0], weights[2])
        self.assertEqual(weights[1], 0.0)
        self.assertEqual(weights[3], 0.0)

    def test_negative_fitness_preserves_minimization_order(self):
        weights = self.selected_weights(population(-9.0, -1.0, 0.0, 1.0))
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in weights))
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])
        self.assertGreater(weights[2], weights[3])

    def test_extreme_float_ranges_have_finite_nonzero_total_weight(self):
        tiny = math.nextafter(0.0, 1.0)
        for values in (
            (tiny, 2.0 * tiny, sys.float_info.max),
            (-sys.float_info.max, 0.0, sys.float_info.max),
            (-tiny, 0.0, tiny),
            (sys.float_info.max, sys.float_info.max),
        ):
            with self.subTest(values=values):
                weights = self.selected_weights(population(*values))
                self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights))
                self.assertGreater(sum(weights), 0.0)
                self.assertTrue(math.isfinite(sum(weights)))
                self.assertGreaterEqual(weights[0], weights[-1])

    def test_nonfinite_candidates_have_zero_selection_probability(self):
        weights = self.selected_weights(
            population(float("nan"), float("inf"), -float("inf"), 1.0, 9.0)
        )
        self.assertEqual(weights[:3], [0.0, 0.0, 0.0])
        self.assertGreater(weights[3], weights[4])
        self.assertGreater(weights[4], 0.0)

    def test_empty_and_all_invalid_populations_fail_explicitly(self):
        for values in ((), (float("nan"),), (float("inf"), -float("inf")), (None,)):
            with self.subTest(values=values):
                with patch("src.solver_template.parent_select_operators.random.choices") as choose:
                    with self.assertRaises(ValueError):
                        fps_parent_selection(population(*values))
                choose.assert_not_called()

    def test_survival_uses_same_current_pool_rules_and_keeps_requested_count(self):
        parents = population(0.0, 9.0)
        offspring = population(math.nextafter(0.0, 1.0), float("nan"), 0.0)
        with patch(
            "src.solver_template.survival_select_operators.random.choices",
            return_value=[parents[0], offspring[-1]],
        ) as choose:
            survivors = fps_survival_selection(parents, offspring)
        self.assertEqual(len(survivors), len(parents))
        candidates, weights = choose.call_args.args
        self.assertEqual(candidates, parents + offspring)
        self.assertEqual(weights, [1.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(choose.call_args.kwargs, {"k": len(parents)})

    def test_survival_invalid_pool_has_no_random_fallback(self):
        with patch("src.solver_template.survival_select_operators.random.choices") as choose:
            with self.assertRaises(ValueError):
                fps_survival_selection(population(float("inf")), population(float("nan")))
        choose.assert_not_called()


if __name__ == "__main__":
    unittest.main()
