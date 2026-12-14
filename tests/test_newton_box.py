import json
import unittest
from pathlib import Path

import numpy as np

from src.classical_methods.newton_box import NewtonBox
from pinn_optimization.reference_active_set import active_set_reference
from pinn_optimization.quadratic_problem import QuadraticProblem


class TestNewtonBox(unittest.TestCase):
    def solve(self, h, b, start, expected, budget=5000, tolerance=1e-10):
        h, b = np.asarray(h, dtype=float), np.asarray(b, dtype=float)
        evaluated = []
        gradient = lambda *x: h @ x + b

        def objective(*x):
            point = np.asarray(x)
            self.assertTrue(((point >= 0) & (point <= 1)).all())
            evaluated.append(point)
            return .5 * point @ h @ point + point @ b

        result = NewtonBox(h).solve(objective, gradient, start, budget)
        self.assertEqual(result.evaluations, len(evaluated))
        np.testing.assert_allclose(evaluated[-1], expected, rtol=0, atol=tolerance)
        return result, evaluated[-1], gradient

    def test_interior_full_step_and_optimal_start(self):
        h, b = 2 * np.eye(2), [-.4, -1.6]
        result, _, _ = self.solve(h, b, [.5, .5], [.2, .8])
        self.assertEqual((result.iterations, result.evaluations, result.systems), (1, 2, 1))
        self.assertEqual(result.stop_reason, "tolerancia")
        result, _, _ = self.solve(h, b, [.2, .8], [.2, .8])
        self.assertEqual((result.iterations, result.evaluations, result.systems), (0, 1, 0))

    def test_boundary_and_simultaneous_hits(self):
        result, point, gradient = self.solve(2 * np.eye(2), [1, -3], [.5, .5], [0, 1])
        self.assertEqual(result.evaluations, 2)
        low, high = gradient(*point)
        self.assertGreater(low, 0)
        self.assertLess(high, 0)

    def test_coupling_and_release(self):
        self.solve([[2, 1], [1, 2]], [-3, -2], [.5, .5], [1, .5])
        result, _, _ = self.solve(2 * np.eye(2), [-.4, -1.6], [0, 1], [.2, .8])
        self.assertEqual(result.stop_reason, "tolerancia")
        self.assertGreater(result.iterations + 1, result.evaluations)

    def test_budget_and_singular_hessian(self):
        result, _, _ = self.solve(2 * np.eye(2), [-.4, -1.6], [.5, .5], [.5, .5], budget=1)
        self.assertEqual(result.stop_reason, "orcamento")
        for matrix in ([[1, 1], [1, 1]], [[1, 0], [0, -1]]):
            with self.assertRaisesRegex(ValueError, "definida positiva"):
                NewtonBox(matrix)

    def test_bfs_derivatives_and_independent_certificate(self):
        config = json.loads(Path("configs/exp03.json").read_text())
        with np.load("results/exp03/baseline.npz") as baseline:
            for name, weights in config["scenarios"].items():
                with self.subTest(scenario=name):
                    problem = QuadraticProblem(baseline["blocks"], baseline["scales"], weights)
                    point, optimum, _ = active_set_reference(problem)
                    start = np.full(problem.dimension, .5)
                    hessian = problem.hessian()
                    for direction in np.eye(problem.dimension):
                        delta = direction * 1e-5
                        numeric = (problem.gradient(start + delta) - problem.gradient(start - delta)) / 2e-5
                        np.testing.assert_allclose(hessian @ direction, numeric, rtol=1e-9, atol=1e-11)
                    result, actual, _ = self.solve(hessian, problem.b, start, point, tolerance=1e-8)
                    self.assertEqual(result.stop_reason, "tolerancia")
                    self.assertLessEqual(problem.kkt(actual), 1e-8)
                    self.assertAlmostEqual(problem.objective(actual), optimum, delta=1e-8)
