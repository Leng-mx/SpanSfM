"""Pose metric regression checks. Run with python -m unittest discover -s benchmarks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from evaluate import score


class PoseTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.gt = Path(root.name) / "gt.npz"
        self.out = Path(root.name) / "pred.npz"
        self.files = np.array([f"frame{i}.jpg" for i in range(6)])
        self.R = np.repeat(np.eye(3)[None], len(self.files), axis=0)
        self.t = np.arange(6.0)[:, None] * np.array([10, 0, 0])
        np.savez(self.gt, files=self.files, R=self.R, t=self.t)

    def test_reordered_similarity(self):
        Q = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        np.savez(self.out, files=self.files[::-1], R=self.R @ Q, t=3 * self.t[::-1] + 1)
        self.assertAlmostEqual(score(self.gt, self.out)["auc1"], 100, delta=1e-3)

    def test_missing_camera(self):
        # Five cameras yield ten successful pairs, out of fifteen input pairs.
        np.savez(self.out, files=self.files[:5], R=self.R[:5], t=self.t[:5])
        result = score(self.gt, self.out)
        self.assertEqual(result["reg"], 5)
        self.assertAlmostEqual(result["auc5"], 100 * 10 / 15, delta=1e-3)

    def test_translation_angle(self):
        # Every baseline has a two-degree error, without any rotation error.
        theta = np.deg2rad(2)
        t = self.t[:, :1] * [np.cos(theta), np.sin(theta), 0]
        np.savez(self.out, files=self.files, R=self.R, t=t)
        result = score(self.gt, self.out)
        self.assertEqual(result["auc1"], 0)
        self.assertAlmostEqual(result["auc5"], 60, places=6)
        self.assertAlmostEqual(result["auc10"], 80, places=6)

    def test_rotation_about_baseline(self):
        # Five out of fifteen pairs see exactly two degrees of rotation.
        c, s = np.cos(np.deg2rad(2)), np.sin(np.deg2rad(2))
        self.R[-1] = [[1, 0, 0], [0, c, -s], [0, s, c]]
        np.savez(self.out, files=self.files, R=self.R, t=self.t)
        result = score(self.gt, self.out)
        self.assertAlmostEqual(result["auc1"], 100 * 10 / 15, delta=1e-3)
        self.assertAlmostEqual(result["auc5"], 100 * 13 / 15, delta=1e-3)

    def test_held_out_view_rejected(self):
        np.savez(self.gt, files=self.files, R=self.R, t=self.t, train=np.arange(6) > 0)
        np.savez(self.out, files=self.files, R=self.R, t=self.t)
        with self.assertRaisesRegex(ValueError, "non-input"):
            score(self.gt, self.out)
