"""Check the standalone inspector with an in-memory camera rig and no GPU."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.explore import pack, write


class InspectorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.points = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1]], dtype=float)

    def model(self, count):
        np.savez(
            self.root / "cloud.npz",
            R=np.repeat(np.eye(3)[None], 3, axis=0),
            t=[[-1, 0, 0], [1, 0, 0], [np.nan] * 3],
            X=self.points,
            rgb=np.arange(9, dtype="u1").reshape(3, 3),
            sparse_count=count,
        )
        return pack(self.root)

    def test_point_order_and_registration(self):
        model = self.model(2)
        self.assertEqual(
            [model[k] for k in ("registered", "cameras", "sparse", "total")],
            [2, 3, 2, 3],
        )
        data = np.frombuffer(base64.b64decode(model["positions"]), "<f4").reshape(-1, 3)
        np.testing.assert_allclose(data, self.points)
        self.assertEqual(base64.b64decode(model["colors"]), bytes(range(9)))

    def test_offline_file(self):
        model = self.model(3)
        model["name"] = "test <model> & desk"
        path = self.root / "preview.html"
        write([model], path)
        html = path.read_text()
        payload = html.split("const models=", 1)[1].split(";\n", 1)[0]
        self.assertEqual(json.loads(payload), [model])
        self.assertNotIn("<model>", html)
        self.assertNotIn("/*MODEL_DATA*/", html)
        with self.assertRaises(FileExistsError):
            write([model], path)

    def test_invalid_boundary(self):
        with self.assertRaises(ValueError):
            self.model(4)
