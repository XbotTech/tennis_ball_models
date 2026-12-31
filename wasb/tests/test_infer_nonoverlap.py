import unittest

from ball_detect.engine.temporal_windows import windows


class TestNonOverlapInference(unittest.TestCase):
    def test_all_lengths(self):
        for width in (3, 5, 7):
            for n in range(width * 4):
                parts = list(windows(range(n), width, width))
                self.assertEqual(len(parts), (n + width - 1) // width)
                self.assertEqual([i for _, keep in parts for i in keep], list(range(n)))
                for batch, keep in parts:
                    self.assertEqual(batch, keep + [keep[-1]] * (width - len(keep)))

    def test_cut_at_missing_frames(self):
        self.assertEqual(list(windows(range(5), 3, 3, [1, 2, 5, 6, 7])),
                         [([0, 1, 1], [0, 1]), ([2, 3, 4], [2, 3, 4])])
        self.assertEqual(list(windows([4, 6], 3, 3)),
                         [([4, 4, 4], [4]), ([6, 6, 6], [6])])

    def test_mismatched_head(self):
        with self.assertRaises(ValueError):
            list(windows(range(10), 5, 3))


def test_default_video_mapping():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import csv
    import cv2
    import numpy as np
    import torch
    from ball_detect.engine.infer_heatmap import process_video

    class Model:
        geometry = dict(width=64, height=64, halfpixel=True)
        consensus_radius = 4

        def __init__(self, width):
            self._frames_in = self._frames_out = width
            self.inputs = []

        def __call__(self, x):
            ids = (x[0, ::3, 0, 0] * 255).round().int().tolist()
            self.inputs.append(ids)
            y = torch.full((1, self._frames_out, 64, 64), -10.)
            for j, fid in enumerate(ids):
                y[0, j, 20, 10+fid] = 10.
            return {0: y}

    with TemporaryDirectory() as tmp, patch("ball_detect.engine.infer_heatmap.imageio.get_writer"):
        root = Path(tmp)
        for n in (1, 2, 11):
            for i in range(n):
                assert cv2.imwrite(str(root/f"{i:04d}.png"), np.full((64,64,3),i,np.uint8))
            for width in (3, 5, 7):
                m = Model(width)
                path = root/"result.csv"
                process_video(m, root, root/"out.mp4", "cpu", normalize="none",
                              use_track=False, fill_gaps=False, pred_csv=path)
                rows = list(csv.DictReader(path.read_text().splitlines()))
                assert [float(r["x"]) for r in rows] == list(range(10,10+n))
                assert [i for batch in m.inputs for i in batch] == list(range(n)) + [n-1]*(-n%width)
