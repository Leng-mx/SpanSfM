"""Small CPU-only regression tests for the point-cloud metrics."""

import unittest

import numpy as np
from geometry import align, distances
from scipy.spatial import cKDTree


class GeometryTests(unittest.TestCase):
    def test_alignment_uses_camera_centres(self):
        rng = np.random.default_rng(70)
        cameras = rng.normal(size=(12, 3))
        points = rng.normal(size=(48, 3))
        R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])

        def transform(x):
            return 2.3 * (x @ R) + [7.0, -4.0, 2.0]

        reference = transform(cameras)
        cameras[3] = np.nan
        np.testing.assert_allclose(
            align(points, cameras, reference), transform(points), atol=1e-12
        )

    def test_no_scale_from_line(self):
        c = np.arange(12).reshape(4, 3)
        with self.assertRaises(ValueError):
            align(c, c, c)

    def test_recall_on_partial_surface(self):
        surface = np.array([[0.0, 0, 0], [0.2, 0, 0], [0.4, 0, 0]])
        d = distances(surface[:2], surface, cKDTree(surface))
        self.assertEqual(d["point_to_mesh_m"], 0)
        self.assertAlmostEqual(d["cd_m"], 0.2 / 3)
        self.assertAlmostEqual(d["precision_5cm"], 1)
        self.assertAlmostEqual(d["recall_5cm"], 2 / 3)
        self.assertAlmostEqual(d["f1_5cm"], 0.8)
