import unittest

import numpy as np

from src.heuristic_methods.nsga2 import crowding, fronts, nondominated_indices, nsga2, polynomial_mutation, sbx


class TestNSGA2(unittest.TestCase):
    def test_dominance_and_duplicates(self):
        values = np.array([[1, 3, 0], [2, 2, 0], [1, 3, 0], [2, 3, 0], [2, 2, 1]])
        levels = list(fronts(values))
        np.testing.assert_array_equal(levels[0], [0, 1, 2])
        np.testing.assert_array_equal(levels[1], [3, 4])
        for seed in range(4):
            rng = np.random.default_rng(seed)
            values = rng.integers(10, size=(200, 3))
            for dim in (2, 3):
                sample = values[:, :dim]
                actual = sample[nondominated_indices(sample)]
                expected = sample[next(fronts(sample))]
                np.testing.assert_array_equal(np.unique(actual, axis=0), np.unique(expected, axis=0))

    def test_crowding_ties_and_constant_axes(self):
        rng = np.random.default_rng(5)
        values = np.array([[0., 1.], [1., 1.], [2., 1.]])
        np.testing.assert_array_equal(crowding(values, rng), [np.inf, 1., np.inf])
        np.testing.assert_array_equal(crowding(np.ones((4, 3)), rng), np.zeros(4))

    def test_variation_at_bounds(self):
        lower, upper = np.zeros((100, 5)), np.ones((100, 5))
        rng = np.random.default_rng(17)
        original = sbx(lower, upper, rng, 0, 20)
        np.testing.assert_array_equal(original[::2], lower)
        np.testing.assert_array_equal(original[1::2], upper)
        children = sbx(lower, upper, rng, 1, 20)
        for points in (children, polynomial_mutation(original, rng, 1, 20)):
            self.assertTrue(((0 <= points) & (points <= 1)).all())
            self.assertTrue(((0 < points) & (points < 1)).any())
        np.testing.assert_array_equal(polynomial_mutation(original, rng, 0, 20), original)

    def test_zdt1_exact_budget_and_reproducibility(self):
        def zdt1(points):
            first = points[:, 0]
            g = 1 + 9 * points[:, 1:].mean(axis=1)
            return np.column_stack((first, g * (1 - np.sqrt(first / g))))

        def solve():
            sizes = []

            def evaluate(points):
                sizes.append(len(points))
                self.assertTrue(((0 <= points) & (points <= 1)).all())
                return zdt1(points)

            states = list(nsga2(evaluate, 5, 17, 64, [1000, 8003]))
            self.assertEqual(sum(sizes), 8003)
            self.assertEqual([state.evaluations for state in states], [1000, 8003])
            return states[-1]

        state = solve()
        self.assertTrue(np.isfinite(state.archive_values).all())
        np.testing.assert_array_equal(state.archive, solve().archive)
        self.assertEqual(len(nondominated_indices(state.archive_values)), len(state.archive))
        x, y = state.front_values.T
        self.assertLess(np.mean(y - (1 - np.sqrt(x))), .015)
        self.assertLess(x.min(), .025)
        self.assertGreater(x.max(), .95)
