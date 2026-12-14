import unittest

import numpy as np

from pinn_optimization.exp04_benchmark.pareto_metrics import (
    comparisons, distinct_indices, farthest_indices, hypervolume,
)


class TestParetoMetrics(unittest.TestCase):
    def test_hypervolume_union_and_outside_reference(self):
        reference = np.full(3, 2.)
        values = np.array([[0., 1., 1.], [1., 0., 1.]])
        self.assertAlmostEqual(hypervolume(values[:1], reference), 2.)
        self.assertAlmostEqual(hypervolume(values, reference), 3.)
        self.assertAlmostEqual(hypervolume(np.vstack([values, [1., 1., 0.]]), reference), 4.)
        self.assertAlmostEqual(hypervolume(np.vstack([values, values]), reference), 3.)
        with self.assertRaises(ValueError):
            hypervolume([[3., 1., 1.]], reference)

    def test_exact_directional_indicators(self):
        reference = np.array([[0., 1., 0.], [1., 0., 0.]])
        same = comparisons(reference, reference)
        self.assertEqual(same["igd_plus"], 0)
        self.assertEqual(same["epsilon"], 0)
        self.assertEqual(same["coverage_to_ref"], 1)
        self.assertEqual(same["coverage_from_ref"], 1)
        worse = comparisons(np.array([[1., 1., 1.]]), reference)
        self.assertAlmostEqual(worse["igd_plus"], np.sqrt(2))
        self.assertEqual(worse["epsilon"], 1)
        self.assertEqual(worse["coverage_to_ref"], 0)
        self.assertEqual(worse["coverage_from_ref"], 1)

    def test_deduplication_and_resampling(self):
        values = np.array([[0., 1.], [1., 0.], [1.1e-11, 1.], [.5, .5], [.5, .5]])
        np.testing.assert_array_equal(distinct_indices(values, 1e-10), [0, 1, 3])
        np.testing.assert_array_equal(distinct_indices(values, 0), [0, 1, 2, 3])
        np.testing.assert_array_equal(farthest_indices(values, 3), [0, 1, 3])
        self.assertEqual(len(set(farthest_indices(np.ones((9, 3)), 8))), 8)
