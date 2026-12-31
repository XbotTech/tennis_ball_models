"""Joint4 inference contracts without external data or checkpoints."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from infer import main, read
from models import joint_tcn, net_geometry
from paths import INFERENCE_MODEL


class Session:
    def __init__(self):
        self.feeds = []

    def get_inputs(self):
        return [
            SimpleNamespace(name=k, shape=s)
            for k, s in (
                ("tracks", ["batch", 256, 13]),
                ("net_points", ["batch", 256, 9]),
                ("net_vis_gate", ["batch", 256]),
            )
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="motion_hit")]

    def run(self, names, feed):
        self.feeds.append(feed)
        n = len(feed["tracks"])
        scores = np.zeros((n, 256, 7), np.float32)
        scores[:, 10, 6] = 0.95
        return (
            scores,
            np.ones((n, 256, 3), np.float32),
            np.zeros((n, 256, 1), np.float32),
        )


class JointInputs(unittest.TestCase):
    def test_default_cli_includes_faults(self):
        session = Session()
        with tempfile.TemporaryDirectory() as d:
            inp = Path(d) / "in.json"
            out = Path(d) / "out.json"
            inp.write_text(
                json.dumps(dict(fps=30, size=[100, 100], points=[[30, 50]] * 30))
            )
            events = [dict(event="hit", frame_index=2, p3_start=2, p3_end=22)]
            with (
                patch("sys.argv", ["infer.py", "--input", str(inp), "--out", str(out)]),
                patch.object(Path, "is_file", return_value=True),
                patch("infer.load_model", return_value=(session, [])) as load,
                patch("infer.p3b.decode", return_value=(None, events)),
            ):
                main()
            load.assert_called_once_with(INFERENCE_MODEL, False)
            res = json.loads(out.read_bytes())
            self.assertEqual([f["frame_index"] for f in res["net_faults"]], [10])
            self.assertFalse(res["net_points_used"])
            np.testing.assert_array_equal(session.feeds[0]["net_points"], 0)

    def test_broadcast_and_mask_across_window_boundary(self):
        session = Session()
        x = np.ones((270, 3), np.float32)
        observed = np.ones(270)
        observed[248:258] = 0
        observed[23:32] = 0
        pts = net_geometry.encode_posts(
            [[10, 20], [90, 20]], [[10, 40], [90, 40]], [100, 100]
        )
        scores, xyz = joint_tcn.predict(
            session, x, None, net_points=pts, observed=observed
        )
        f = session.feeds[0]
        self.assertEqual(scores.shape, (270, 7))
        np.testing.assert_array_equal(xyz, 1)
        np.testing.assert_array_equal(f["tracks"][:, :, 12], 1)
        np.testing.assert_array_equal(
            f["net_points"], np.broadcast_to(pts, (2, 256, 9))
        )
        np.testing.assert_array_equal((f["net_vis_gate"] == 0).sum(1), [8, 10])
        np.testing.assert_array_equal(f["net_vis_gate"][1, 234:244], 0)

    def test_dynamic_inputs_and_missing_posts(self):
        with tempfile.TemporaryDirectory() as d:
            inp = Path(d) / "test.json"
            inp.write_text(
                json.dumps(
                    dict(
                        fps=30,
                        size=[100, 100],
                        points=[[30, 30]] * 2,
                        net_points=[None, [[10, 20], [90, 20]]],
                        net_feet=[[10, 40], [90, 40]],
                        corners=[
                            [[5, 90], [90, 90], [75, 15], [25, 15]],
                            [[6, 90], [90, 90], [75, 15], [25, 15]],
                        ],
                    )
                )
            )
            x, c, q = read(inp, with_net=True, with_posts=True)
        session = Session()
        joint_tcn.predict(session, x, c, net_points=q)
        f = session.feeds[0]
        np.testing.assert_array_equal(f["net_points"][0, 0], 0)
        np.testing.assert_array_equal(f["net_points"][0, -1], q[1])
        np.testing.assert_allclose(f["tracks"][0, :3, 4], [0.05, 0.06, 0.06])
        np.testing.assert_array_equal(f["net_vis_gate"], 1)
        with self.assertRaises(ValueError):
            joint_tcn.predict(session, x, c, net_points=q[:1])
        with self.assertRaises(ValueError):
            joint_tcn.predict(session, x, c, observed=[1, 2])
