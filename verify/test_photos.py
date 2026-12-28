"""Exercise folder handling on CPU without importing the reconstruction pipeline."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from spansfm import __main__ as cli
from spansfm.photos import prepare


class PhotoInput(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "capture"
        self.source.mkdir()
        self.output = self.root / "model"
        self.names = [f"frame {i:02}.JPG" for i in range(7)]
        for name in reversed(self.names):
            Image.new("RGB", (64, 48)).save(self.source / name)

    def invoke(self, *options, source=None, output=None):
        argv = [
            "spansfm",
            str(source or self.source),
            str(output or self.output),
            *options,
        ]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            cli.main()

    def test_raw_folder(self):
        def inspect(args, scenes):
            (folder,) = scenes
            self.assertFalse(folder.is_relative_to(self.source))
            meta = json.loads((folder / "input.json").read_text())
            self.assertEqual(meta["files"], self.names)
            self.assertEqual(meta["K"], [[50, 0, 31.5], [0, 50, 23.5], [0, 0, 1]])
            for name in self.names:
                link = folder / "images" / name
                self.assertTrue(link.is_symlink())
                self.assertTrue(link.samefile(self.source / name))

        with patch.object(cli, "run", side_effect=inspect) as run:
            self.invoke("--fx", "50")
        self.assertFalse(run.call_args.args[1][0].exists())
        self.assertEqual(sorted(p.name for p in self.source.iterdir()), self.names)

    def test_cleanup_on_solver_error(self):
        def fail(args, scenes):
            meta = json.loads((scenes[0] / "input.json").read_text())
            self.assertEqual(meta["K"][1][1], 48)
            raise RuntimeError("solver error")

        with (
            patch.object(cli, "run", side_effect=fail) as run,
            self.assertRaisesRegex(RuntimeError, "solver error"),
        ):
            self.invoke("--fx", "50", "--fy", "48")
        self.assertFalse(run.call_args.args[1][0].exists())
        self.assertFalse(self.output.exists())

    def test_bad_arguments(self):
        with patch.object(cli, "run") as run, redirect_stderr(io.StringIO()):
            for options in (
                (),
                ("--fy", "50"),
                ("--batch", "--fx", "50"),
                ("--fx", "0"),
                ("--fx", "nan"),
                ("--fx", "50", "--fy", "-3"),
            ):
                with self.subTest(options=options), self.assertRaises(SystemExit):
                    self.invoke(*options)
            with self.assertRaises(SystemExit):
                self.invoke("--fx", "50", output=self.source / "model")
            Image.new("L", (64, 48)).save(self.source / self.names[2])
            with self.assertRaises(SystemExit):
                self.invoke("--fx", "50")
            run.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_prepared_and_batch(self):
        scene = self.root / "dataset" / "desk"
        with redirect_stdout(io.StringIO()):
            prepare(self.source, scene, 50)
        with patch.object(cli, "run") as run:
            self.invoke(source=scene)
            self.assertEqual(run.call_args.args[1], [scene])
            self.invoke("--batch", "--warmup", "--runs", "3", source=scene.parent)
            args, folders = run.call_args.args
            self.assertEqual(folders, [scene])
            self.assertTrue(args.batch and args.warmup)
            self.assertEqual(args.runs, 3)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.invoke("--fx", "50", source=scene)
