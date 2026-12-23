import csv
import json
import sys
from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

import main
from fusion import Stabilizer, Tracker, fuse
from video_io import homography, new_run, project


ROOT = Path(__file__).resolve().parents[1]


class CommonTests(unittest.TestCase):
    def test_horizon_and_outside(self):
        self.assertIsNone(project(np.zeros((3, 3)), (0, 0), (20, 20)))
        self.assertIsNone(project(np.eye(3), (-1, 2), (20, 20)))
        self.assertIsNone(project(np.eye(3), (20, 2), (20, 20)))

    def test_invalid_calibration(self):
        with self.assertRaises(ValueError):
            homography([[0, 0], [2, 2], [0, 2], [2, 0]], (20, 20))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/"existing").touch()
            with self.assertRaises(FileExistsError):
                new_run(folder)

    def test_demo_video_and_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, str(ROOT/"main.py"), "--demo", "--limit",
                            "12", "--output", folder], check=True, cwd=folder)
            result = Path(folder)
            self.assertEqual(json.loads((result/"summary.json").read_text())["frames"], 12)
            with (result/"tracks.csv").open() as log:
                rows = list(csv.DictReader(log))
            self.assertEqual(len(rows), 12*2)
            cap = cv2.VideoCapture(str(result/"preview.mp4"))
            try:
                self.assertEqual(sum(cap.read()[0] for _ in range(13)), 12)
            finally:
                cap.release()
            self.assertGreater((result/"trajectories.png").stat().st_size, 0)


class FusionTests(unittest.TestCase):
    def test_four_camera_calibration(self):
        cams = json.loads((ROOT/"cameras.json").read_text())["cameras"]
        matrices, bounds = main.geometry(cams)
        self.assertEqual(bounds, (2990, 1281))
        for k, cam in cams.items():
            self.assertEqual(project(matrices[k], cam["corners"][0], bounds),
                             tuple(cam["origin"]))

    def test_same_camera_cannot_merge(self):
        samples = [("A", (1, 2)), ("B", (2, 2)), ("A", (3, 2))]
        self.assertEqual(len(fuse(samples, 5)), 2)
        self.assertEqual(fuse(samples, 5), fuse(reversed(samples), 5))

    def test_no_chain_merge(self):
        self.assertEqual(len(fuse([("A", (1, 2)), ("B", (4, 2)), ("C", (7, 2))], 4)), 2)

    def test_handoff_and_timeout(self):
        tracking = Tracker(10, 1, .5)
        tracking.update([((0, 0), ("A",))])
        self.assertEqual(tracking.update([((4, 6), ("B",))])[0][:2], (1, (2, 3)))
        tracking.update([])
        self.assertIsNone(tracking.update([((4, 6), ("C",))])[0][3])
        tracking.update([])
        tracking.update([])
        self.assertEqual(tracking.update([((4, 6), ("C",))])[0][0], 2)

    def test_low_texture(self):
        frame = np.zeros((128, 128, 3), np.uint8)
        np.testing.assert_array_equal(Stabilizer(frame)(frame), frame)

    def test_sync(self):
        self.assertEqual(main.same_fps([30.0]*4), 30.)
        with self.assertRaises(ValueError):
            main.same_fps([25, 30, 30, 30])

    def test_complete_handoff(self):
        cams = main.simulation()["cameras"]
        mats, bounds = main.geometry(cams)
        tracker = Tracker(45, 8, .55)
        for _, samples in main.synthetic(cams):
            obs = [(k, project(mats[k], pt, bounds)) for k, pt in samples]
            data = tracker.update(fuse(obs, 16))
            self.assertEqual({r[0] for r in data}, {1, 2})
