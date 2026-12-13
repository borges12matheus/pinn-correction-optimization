import unittest

import numpy as np

from pinn_optimization.quadratic_problem import QuadraticProblem
from pinn_optimization.reference_active_set import active_set_reference


class TestActiveSet(unittest.TestCase):
    def check_optimum(self, matrix, constant, expected):
        problem = QuadraticProblem(np.array([np.column_stack((matrix, constant))]), [1.], [1.])
        point, value, kkt = active_set_reference(problem)
        self.assertLess(kkt, 1e-9)
        self.assertAlmostEqual(value, expected, places=12)
        self.assertTrue(np.all((0 <= point) & (point <= 1)))
        return point

    def test_interior_and_boundary(self):
        np.testing.assert_allclose(self.check_optimum(np.eye(2), [-.3, -.7], 0.), [.3, .7])
        np.testing.assert_allclose(self.check_optimum(np.eye(2), [.2, -1.3], .13), [0., 1.])

    def test_singular_face_with_infeasible_minimum_norm_solution(self):
        # x + 2y = 2.8; a solução irrestrita de norma mínima tem y = 1.12.
        point = self.check_optimum([[1., 2.]], [-2.8], 0.)
        self.assertAlmostEqual(point @ [1., 2.], 2.8)
