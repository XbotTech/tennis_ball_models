"""Run in tcn/ with python -m unittest discover -s tests."""

import unittest

import numpy as np
import torch

from infer import decode_net_faults
from models.net_geometry import encode
from net_contact import NetCordExtension
from train_netfault import NetFaultHead


class NetFaultTests(unittest.TestCase):
    def test_pair(self):
        np.testing.assert_allclose(
            encode([[100, 35], [900, 45]], [1000, 100]), [0.1, 0.35, 0.9, 0.45, 1]
        )
        np.testing.assert_array_equal(encode(None, [1000, 100]), np.zeros(5))
        with self.assertRaises(ValueError):
            encode([[3, 1], [2, 1]], [10, 10])

    def test_independent_peaks(self):
        # Two peaks within a rally, one before the final hit, two outside.
        events = [
            {"event": "hit", "frame_index": t, "p3_start": 10, "p3_end": 65}
            for t in (10, 40)
        ]
        p = np.zeros(110)
        p[[0, 13, 26, 43, 50, 79, 109]] = [0.85, 0.849, 0.9, 0.97, 0.86, 0.95, 0.88]
        found = decode_net_faults(p, events=events)
        self.assertEqual([r["frame_index"] for r in found], [26, 43])
        self.assertEqual([r["hit_frame"] for r in found], [10, 40])
        self.assertEqual(
            [r["frame_index"] for r in decode_net_faults(p)], [0, 26, 43, 79, 109]
        )
        self.assertEqual(
            [r["frame_index"] for r in decode_net_faults(p, 0.94, events)], [43]
        )

    def test_no_rallies(self):
        from infer import decode
        from unittest.mock import patch

        scores = np.zeros((40, 7), np.float32)
        scores[17, 6] = 0.89
        with patch("infer.p3b.decode", return_value=(None, [])):
            result = decode(scores, None, scores, [], False)
            old = decode(scores[:, :6], None, scores, [], False)
        self.assertEqual(result["net_fault_threshold"], 0.85)
        self.assertEqual(result["net_faults"], [])
        self.assertEqual(result["rallies"], [])
        self.assertEqual(result["events"], old["events"])
        self.assertNotIn("net_faults", old)

    def test_missing_net(self):
        torch.set_num_threads(1)
        head = NetFaultHead(with_net=True).eval()
        torch.nn.init.normal_(head.geometry.weight)
        args = (
            torch.randn(2, 512, 256),
            torch.ones(2, 256, 13),
            torch.randn(2, 256, 3),
        )
        bad = torch.rand(2, 5)
        bad[:, -1] = 0
        with torch.no_grad():
            torch.testing.assert_close(
                head(*args, bad), head(*args, torch.zeros_like(bad))
            )

    def test_future_cord_preserves_fault(self):
        model = NetCordExtension()
        base = torch.randn(2, 256, requires_grad=True)
        features = torch.randn(2, 32, 256, requires_grad=True)
        out = model(features, base)
        torch.testing.assert_close(out.sum(-1), torch.ones_like(base))
        torch.testing.assert_close(out[:, :, 1], base.sigmoid())
        out[:, :, 2].sum().backward()
        self.assertIsNone(base.grad)
        self.assertIsNone(features.grad)
