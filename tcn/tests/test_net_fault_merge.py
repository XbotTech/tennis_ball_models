"""Regression tests for the 30 fps net-fault postprocessor."""
import unittest
from unittest.mock import patch

import numpy as np

from infer import decode, decode_net_faults


class NetFaultMergeTests(unittest.TestCase):
    def test_second_peak_owns_score_and_context_even_when_lower(self):
        prob = np.full(25, 0.5)
        prob[[5, 20]] = [0.98, 0.86]
        events = [
            dict(event="hit", frame_index=2, p3_start=2, p3_end=11),
            dict(event="hit", frame_index=15, p3_start=15, p3_end=24),
        ]
        both = decode_net_faults(prob, events=events, keep_duplicates=True)
        self.assertEqual([e["frame_index"] for e in both], [5, 20])
        merged = decode_net_faults(prob, events=events)
        self.assertEqual(merged, [both[1]])
        self.assertEqual(merged[0]["score"], 0.86)
        self.assertEqual(merged[0]["hit_frame"], 15)
        self.assertEqual(merged[0]["p3_start"], 15)

    def test_interval_and_valley_boundaries(self):
        for dt, valley, expected in [
            (10, 0.50, [10]), (15, 0.50, [15]),
            (15, 0.499, [0, 15]), (16, 0.80, [0, 16]),
        ]:
            with self.subTest(dt=dt, valley=valley):
                p = np.full(dt + 1, 0.8)
                p[0], p[5], p[-1] = 0.91, valley, 0.96
                self.assertEqual([e["frame_index"] for e in decode_net_faults(p)], expected)

    def test_disjoint_pairs_and_empty_input(self):
        p = np.full(51, 0.65)
        self.assertEqual(decode_net_faults(p), [])
        p[[1, 13, 25, 37, 49]] = 0.93
        self.assertEqual([e["frame_index"] for e in decode_net_faults(p)], [13, 37, 49])

    def test_filter_geometry_before_merging(self):
        p = np.full(30, 0.6)
        p[[5, 18]] = [0.9, 0.93]
        x = np.tile([0.5, 0.24, 1], (len(p), 1))
        x[5, 1] = 0.42
        q = np.array([0.1, 0.4, 0.9, 0.4, 0.1, 0.5, 0.9, 0.5, 1])
        for posts in (q, np.tile(q, (len(p), 1))):
            result = decode_net_faults(p, obs=x, posts=posts)
            self.assertEqual([e["frame_index"] for e in result], [5])

    def test_seven_channel_decode_only_changes_net_faults(self):
        scores = np.zeros((40, 7))
        scores[6:19, 6] = 0.65
        scores[[6, 18], 6] = [0.97, 0.89]
        x = np.zeros((40, 3))
        events = [
            dict(event="hit", frame_index=6, p3_start=6, p3_end=18, is_volley=True),
            dict(event="bounce", frame_index=18, p3_start=6, p3_end=18),
        ]
        def legacy(*args, **kwargs):
            return None, [e.copy() for e in events]

        with patch("infer.p3b.decode", side_effect=legacy):
            normal = decode(scores[:, :6], x, x, [], True)
            result = decode(scores, x, x, [], True)
        self.assertEqual([e["frame_index"] for e in result.pop("net_faults")], [18])
        self.assertEqual(result.pop("net_fault_threshold"), 0.85)
        self.assertEqual(result, normal)
