import json
import unittest
from pathlib import Path

import numpy as np

from pinn_optimization.benchmark_solvers import optimize
from pinn_optimization.quadratic_problem import QuadraticProblem


class TestOptimizers(unittest.TestCase):
    config = json.loads((Path(__file__).resolve().parents[1] / "configs/exp03.json").read_text())

    def setUp(self):
        self.target = np.array([-.2, .2, .4, .7, 1.2])
        q = np.diag([1., .8, 1.2, .6, .5])
        self.problem = QuadraticProblem([np.column_stack([q, -q @ self.target])], [1.], [1.])
        self.optimum = self.problem.objective(np.clip(self.target, 0, 1))

    def optimize(self, name, budget=5000):
        return optimize(
            self.problem, name, self.config["methods"][name], budget,
            x0=np.array([1., .1, 0., 1., 0.]), seed=7,
        )

    def test_synthetic_box_and_counters(self):
        for name in self.config["methods"]:
            with self.subTest(name=name):
                result = self.optimize(name)
                self.assertLessEqual(result.n_eval_f, 5000)
                self.assertEqual(result.history[-1][1], result.n_eval_f)
                self.assertEqual(result.n_eval_grad > 0, name == "BFGS")
                self.assertTrue(np.all((0 <= result.theta) & (result.theta <= 1)))
                self.assertAlmostEqual(result.f_best, self.problem.objective(result.theta))
                self.assertTrue(np.all(np.diff([value for _, value in result.improvements]) < 0))
                self.assertLessEqual(result.f_best - self.optimum, 1e-7 if name in ("Powell", "BFGS") else .3)

    def test_precise_budget_and_seed_for_stochastic_methods(self):
        for name in ("AG", "SA", "FA"):
            with self.subTest(name=name):
                first = self.optimize(name, 37)
                second = self.optimize(name, 37)
                self.assertEqual(first.n_eval_f, 37)
                self.assertEqual(first.stop_reason, "orcamento")
                np.testing.assert_array_equal(first.theta, second.theta)
                self.assertEqual(first.improvements, second.improvements)
