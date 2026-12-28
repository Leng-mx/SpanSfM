"""Check timing boundaries, paired results and reproducibility without a GPU."""

import io
import unittest
from contextlib import redirect_stdout

from baselines import RESULTS, check_model, clocks, report, view_table
from report import read


class BaselineTests(unittest.TestCase):
    def test_shared_front_end_is_charged_once(self):
        front = {
            "width": 1752,
            "total_s": 10,
            "stages_s": dict(
                setup=1,
                extraction=2,
                prior_removal_and_check=1,
                matching_and_verification=6,
            ),
        }
        pose = dict(n=5, reg=4, points=120)
        stats = dict(
            method="colmap",
            n=5,
            registered=4,
            sparse=120,
            fixed_intrinsics=True,
            sfm_from_db_s=7,
            wall_s=14,
        )
        check_model("colmap", stats, pose)
        timing = clocks("colmap", stats, front)
        self.assertEqual(timing["front_other_s"], 2)
        self.assertEqual(timing["solver_s"], 7)
        self.assertEqual(timing["total_s"], 17)
        with self.assertRaises(ValueError):
            check_model("colmap", stats, dict(pose, reg=5))

    def test_selected_span_model_must_be_median(self):
        runs = [
            dict(extraction_s=1, matching_s=1, solver_s=s, total_s=s + 2)
            for s in (4, 1, 2)
        ]
        common = dict(
            timings=runs, warmup=True, feature_width=640, n=4, registered=4, points=100
        )
        correct = dict(common, selected_run=2, **runs[2])
        self.assertEqual(clocks("spansfm", correct, None)["total_s"], 4)
        with self.assertRaises(ValueError):
            clocks("spansfm", dict(common, selected_run=0, **runs[0]), None)
        with self.assertRaises(ValueError):
            clocks("spansfm", dict(correct, selected_run=0), None)

    def test_pose_and_geometry_use_the_same_models(self):
        clouds = read(RESULTS / "baselines-geometry.csv")
        for row in read(RESULTS / "baselines.csv"):
            ours = row["method"] == "spansfm"
            match = [
                g
                for g in clouds
                if (g["scene"], g["method"]) == (row["scene"], row["method"])
            ]
            outputs = {g["output"]: int(g["points"]) for g in match}
            self.assertEqual(outputs["fused" if ours else "tracks"], int(row["points"]))
            if ours:
                self.assertGreater(outputs["fused"], outputs["tracks"])
            stages = ("extraction_s", "matching_s", "front_other_s", "solver_s")
            self.assertAlmostEqual(
                sum(float(row[k]) for k in stages), float(row["total_s"])
            )

    def test_published_tables(self):
        with redirect_stdout(io.StringIO()) as scan:
            report(RESULTS)
        self.assertEqual(scan.getvalue(), (RESULTS.parent / "baselines.md").read_text())
        with redirect_stdout(io.StringIO()) as views:
            view_table(RESULTS)
        self.assertIn(
            views.getvalue().strip(), (RESULTS.parents[1] / "README.md").read_text()
        )
