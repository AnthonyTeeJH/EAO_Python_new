import unittest
import numpy as np
import sys
import os

# Ensure the src module can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.problem_template.CMOP_generator import CMOP_Generator_Numba

class TestCMOPGenerator(unittest.TestCase):
    def setUp(self):
        # Default chromosome from the DAS-CMOP paper
        self.default_phi = {
            'K': 1, 'P': 1, 'Q': 2,
            'a': 20.0, 'b': 0.5,
            'e': 0.51, 'd': 0.5,
            'r': 0.1
        }
        self.m = 3
        self.n = 10
        self.cmop = CMOP_Generator_Numba(self.m, self.n, self.default_phi)

    def test_initialization(self):
        """Test if the generator initializes matrices and arrays correctly."""
        self.assertEqual(self.cmop.m, self.m)
        self.assertEqual(self.cmop.n, self.n)
        self.assertEqual(len(self.cmop.H), max(1, self.default_phi['Q']))
        self.assertEqual(self.cmop.S.shape, (max(1, self.default_phi['Q']), 2, 2))
        self.assertEqual(len(self.cmop.alpha_arr), self.m)

    def test_output_shape_and_types(self):
        """Test if the evaluation returns the correct shape and data types."""
        x = [0.5] * self.n
        f_vec, cv_score = self.cmop.test(x)
        
        self.assertIsInstance(f_vec, np.ndarray)
        self.assertEqual(len(f_vec), self.m)
        self.assertIsInstance(cv_score, float)
        self.assertTrue(cv_score >= 0.0) # CV must be non-negative

    def test_dimension_mismatch(self):
        """Test if ValueError is raised when input dimension is wrong."""
        x_wrong = [0.5] * (self.n + 1)
        with self.assertRaisesRegex(ValueError, f"Input dimension must be {self.n}"):
            self.cmop.test(x_wrong)

    def test_no_constraints(self):
        """Test if CV is exactly 0 when K=0, P=0, Q=0 (Constraints disabled)."""
        no_constraint_phi = {
            'K': 0, 'P': 0, 'Q': 0,
            'a': 20.0, 'b': -1.0,
            'e': 0.51, 'd': 0.5,
            'r': 0.1
        }
        cmop_unconstrained = CMOP_Generator_Numba(self.m, self.n, no_constraint_phi)
        x = [0.2, 0.4, 0.6, 0.8] + [0.5] * (self.n - 4)
        f_vec, cv_score = cmop_unconstrained.test(x)
        
        self.assertEqual(cv_score, 0.0)

    def test_distance_function_beta(self):
        """Test the effect of beta function. When x_mn = 0.5, beta should be 0."""
        # Because beta = sum((x_mn - 0.5)^2).
        # We test two points: one exactly at 0.5, one off.
        x_optimal = [0.1, 0.2] + [0.5] * 8
        x_suboptimal = [0.1, 0.2] + [0.6] * 8
        
        f_opt, _ = self.cmop.test(x_optimal)
        f_sub, _ = self.cmop.test(x_suboptimal)
        
        # Since alpha is the same (x_m1 is the same), the difference in f is exactly beta
        # beta for suboptimal = 8 * (0.6 - 0.5)^2 = 8 * 0.01 = 0.08
        diff = f_sub[0] - f_opt[0]
        self.assertAlmostEqual(diff, 0.08, places=6)

if __name__ == '__main__':
    unittest.main()
