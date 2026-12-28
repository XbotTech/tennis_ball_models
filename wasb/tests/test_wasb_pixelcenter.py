"""CPU-only regression tests for the WASB pixel-center label and inference paths."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from ball_detect.datasets.label_geometry import label_mapper
from ball_detect.datasets.tracknet import TrackNetDataset
from ball_detect.datasets.wasb import WasbDataset
from ball_detect.engine.infer_heatmap import _video_geometry
from ball_detect.letterbox import build_letterbox_transform
from ball_detect.tools.rebuild_512_dataset import rebuild_clip


class TestPixelCenter(unittest.TestCase):
    def test_resize_inverse_matches_opencv_ramps(self):
        for w, h in [(1920, 1080), (1280, 720), (1888, 1080), (2158, 1080), (720, 1280)]:
            lb = build_letterbox_transform(w, h, 640, 360, halfpixel=True)
            yy, xx = np.indices((h, w), dtype=np.float32)
            ramp = cv2.resize(cv2.merge([xx, yy]), (lb.resized_w, lb.resized_h))
            for i, j in [(0, 0), (43, 98), (lb.resized_w - 1, lb.resized_h - 1)]:
                u = i + lb.pad_x, j + lb.pad_y
                raw = lb.model_to_raw(*u)
                np.testing.assert_allclose(raw, ramp[j, i], atol=0.0003)
                np.testing.assert_allclose(lb.raw_to_model(*raw), u, atol=1e-9)

    def test_cached_and_direct_labels_agree_after_second_resize(self):
        with TemporaryDirectory() as tmp:
            clip = Path(tmp) / "tennis_640x360/train/one"
            clip.mkdir(parents=True)
            root = clip.parents[1]
            (root / "legacy_geometry.json").write_text('{"train/one": [1888,1080]}')
            old = build_letterbox_transform(1888, 1080, 640, 360)
            aligned = build_letterbox_transform(1888, 1080, 640, 360, True)
            online = build_letterbox_transform(640, 360, 512, 288, True)
            raw = (1523.23, 821.98)
            expected = online.raw_to_model(*aligned.raw_to_model(*raw))
            actual = label_mapper(clip, online)(*old.raw_to_model(*raw))
            np.testing.assert_allclose(actual, expected)
            with self.assertRaises(ValueError):
                label_mapper(clip.parent / "unknown", online)

    def test_both_loaders_and_flip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = root / "game8/Clip1"
            (clip / "frames").mkdir(parents=True)
            (clip / "build_meta.json").write_text(json.dumps(dict(
                src_w=1920, src_h=1080, scale=1/3, pad_x=0, pad_y=0, halfpixel=False)))
            lines = ["file name,visibility,x-coordinate,y-coordinate,status,usable"]
            for i in range(3):
                frame = np.zeros((360, 640, 3), np.uint8)
                frame[200, 100] = 255
                cv2.imwrite(str(clip / "frames" / f"{i}.png"), frame)
                lines.append(f"{i}.png,{i},100.33333333,200.33333333,0,1")
            (clip / "Label.csv").write_text("\n".join(lines))
            kw = dict(width=640, height=360, halfpixel=True)
            ds = WasbDataset([clip], horizontal_flip_p=0, target_type="binary", **kw)
            check = TrackNetDataset(root, games=[8], **kw)
            self.assertEqual(ds._clips[0]["labels"], check._clips[0]["labels"])
            self.assertEqual(ds._clips[0]["labels"][0], (0, 0., 0.))
            np.testing.assert_allclose(ds._clips[0]["labels"][1], (1, 100, 200))
            x, y = ds[0]
            ds.horizontal_flip_p = 1
            xf, yf = ds[0]
            self.assertTrue(xf.equal(x.flip(-1)) and yf.equal(y.flip(-1)))
            kw["halfpixel"] = False
            old = WasbDataset([clip], **kw)
            self.assertEqual(old._clips[0]["labels"][1][1], 100.33333333)

    def test_rebuild_and_reload_exactly_once(self):
        with TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            (src / "frames").mkdir(parents=True)
            lines = ["file name,visibility,x-coordinate,y-coordinate,status,usable"]
            for i in range(3):
                cv2.imwrite(str(src / "frames" / f"{i}.png"), np.zeros((90, 160, 3), np.uint8))
                lines.append(f"{i}.png,2,41,31,0,1")
            (src / "Labels.csv").write_text("\n".join(lines))
            rebuild_clip(src, dst, 80, 45, True, False)
            ds = WasbDataset([dst], width=80, height=45, halfpixel=True)
            self.assertEqual(ds._clips[0]["labels"][1], (2, 20.25, 15.25))

    def test_legacy_calibration_separate_from_aligned_inverse(self):
        d = [{"xy": (100., 200.), "peak": .95, "score": 1.}]
        model = SimpleNamespace(geometry=dict(width=640, height=360, halfpixel=False))
        def result():
            return _video_geometry(model, 1920, 1080)[1](d)[0]["xy"]
        self.assertEqual(result(), (300., 600.))
        model.legacy_x_calibration = True
        self.assertEqual(result(), (301., 600.))
        with self.assertRaises(ValueError):
            _video_geometry(model, 1280, 720)
        model.geometry["halfpixel"] = True
        with self.assertRaises(ValueError):
            result()
        model.legacy_x_calibration = False
        self.assertEqual(result(), (301., 601.))


if __name__ == "__main__":
    unittest.main()
