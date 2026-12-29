"""Small CPU-only regression tests for the point-cloud metrics."""

import unittest

import numpy as np
from compare_clouds import detail_view
from geometry import align, distances
from scipy.spatial import cKDTree


class GeometryTests(unittest.TestCase):
    def test_normal_projection_keeps_row_scale_and_offset(self):
        u = np.linspace(-0.4, 0.2, 200)
        v = 0.3 * u
        x, y, zoom = detail_view(u, v)
        self.assertEqual(zoom, 1)
        np.testing.assert_array_equal(x, u)
        np.testing.assert_array_equal(y, v)

    def test_collapsed_projection_is_magnified_isotropically(self):
        # A distant point should not prevent inspection of the main cluster.
        u = np.r_[np.linspace(0.044, 0.047, 1000), 1.8]
        v = 0.5 * u - 0.048
        uv = np.column_stack([u, v])
        x, y, zoom = detail_view(u, v)
        self.assertEqual(zoom, 200)
        np.testing.assert_allclose(
            np.column_stack([x, y]), (uv - np.median(uv, 0)) * zoom
        )
        np.testing.assert_array_equal(np.column_stack([u, v]), uv)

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
