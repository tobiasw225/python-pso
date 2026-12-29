import unittest

import numpy as np

from pso.eval_funcs import eval_rastrigin
from pso.pso_np import run_pso


class TestNumpyPSO(unittest.TestCase):
    def test_rastrigin_preserves_the_project_formula(self):
        points = np.array([[0, 0], [1, 2], [-2, 2]])
        np.testing.assert_allclose(eval_rastrigin(points, axis=1), [0, 25, 8])
        self.assertAlmostEqual(eval_rastrigin(points[1]), 25.0)

    def test_returns_best_evaluated_point_and_fractional_score(self):
        batches = []

        def objective(points):
            batches.append(points.copy())
            return np.sum((points - 0.1) ** 2, axis=1) + 0.125

        point, score = run_pso(5, 3, 8, objective=objective, bound=0.25, seed=7)
        self.assertEqual(np.shape(batches), (8, 5, 3))
        visited = np.vstack(batches)
        self.assertTrue(np.all(np.abs(visited) <= 0.25))
        scores = np.array([np.dot(x - 0.1, x - 0.1) + 0.125 for x in visited])
        self.assertAlmostEqual(score, scores.min())
        np.testing.assert_array_equal(point, visited[scores.argmin()])

    def test_keeps_an_earlier_best_when_the_particle_moves(self):
        visited = []

        def objective(points):
            visited.append(points.copy())
            return np.sum((points - visited[0]) ** 2, axis=1)

        point, score = run_pso(1, 1, 2, objective=objective, seed=42)
        self.assertFalse(np.array_equal(visited[0], visited[1]))
        np.testing.assert_array_equal(point, visited[0][0])
        self.assertEqual(score, 0.0)

    def test_seeded_default_matches_the_single_particle_objective(self):
        point, score = run_pso(12, 4, 30, seed=23)
        again, repeated_score = run_pso(12, 4, 30, seed=23)
        self.assertEqual(point.shape, (4,))
        self.assertAlmostEqual(score, eval_rastrigin(point))
        np.testing.assert_array_equal(again, point)
        self.assertEqual(repeated_score, score)

    def test_rejects_invalid_inputs(self):
        for args in [(0, 2, 1), (1, 0, 1), (1, 2, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                run_pso(*args)
        with self.assertRaises(ValueError):
            run_pso(2, 1, 1, bound=-1)
        with self.assertRaises(ValueError):
            run_pso(2, 1, 1, objective=lambda x: x.sum())
        with self.assertRaises(ValueError):
            run_pso(2, 1, 1, objective=lambda x: np.array([0.0, np.nan]))
