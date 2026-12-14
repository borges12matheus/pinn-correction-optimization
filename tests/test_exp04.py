import unittest

import numpy as np

from pinn_optimization.exp04_benchmark.multiobjective import bfgs_snapshots, certified_weights, errors, spread_weights
from pinn_optimization.quadratic_problem import QuadraticProblem
from pinn_optimization.reference_active_set import active_set_reference


class TestEXP04(unittest.TestCase):
    def setUp(self):
        self.blocks = np.array([[[1., 2., -2.8], [0., 0., 0.]],
                                [[1., 0., -.2], [0., 1., -.3]],
                                [[1., 0., -.8], [0., 2., -.8]]])

    def test_batched_reference_matches_exp03_and_retains_singular_candidates(self):
        weights = np.vstack((np.eye(3), [1 / 3] * 3, [0, .5, .5]))
        ids, points, values, kkt, cost = certified_weights(weights, self.blocks, 1e-9)
        self.assertEqual(cost["faces"], len(weights) * 3**2)
        self.assertEqual(cost["linear_systems"], len(weights) * (3**2 - 2**2))
        self.assertEqual(cost["evaluations"], len(points))
        self.assertLessEqual(kkt.max(), 1e-9)
        self.assertTrue(((0 <= points) & (points <= 1)).all())
        self.assertGreaterEqual((ids == 0).sum(), 2)
        np.testing.assert_allclose(points[ids == 0] @ [1., 2.], 2.8)
        for index, weight in enumerate(weights):
            _, value, _ = active_set_reference(QuadraticProblem(self.blocks, np.ones(3), weight))
            np.testing.assert_allclose(values[ids == index] @ weight, value, atol=1e-12)

    def test_weight_order_and_bfgs_budget(self):
        weights = np.array(list(spread_weights(10)))
        np.testing.assert_array_equal(weights[:3], np.eye(3))
        np.testing.assert_allclose(weights[3], np.full(3, 1 / 3))
        self.assertEqual(len(weights), len(np.unique(weights, axis=0)))
        config = dict(checkpoints=[13, 30, 53], ws_steps={"bfgs": 10}, bfgs_initial_theta=.5,
                      bfgs=dict(epsilon=1e-8, iter_max=500, armijo=.0001))
        states = bfgs_snapshots(self.blocks, config)
        self.assertEqual([state[0]["evaluations"] for state in states], config["checkpoints"])
        for cost, front, archive in states:
            self.assertGreater(cost["gradients"], 0)
            for points, values, weights in (front, archive):
                self.assertTrue(((0 <= points) & (points <= 1)).all())
                np.testing.assert_allclose(errors(points, self.blocks), values)
                np.testing.assert_allclose(weights.sum(axis=1), 1)
