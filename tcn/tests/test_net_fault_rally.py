"""Regression coverage for the final shot's conditional 30-frame net window."""
import unittest
from unittest.mock import patch

import numpy as np

from infer import decode, decode_net_faults


def hit(t, start=10, end=70):
    return dict(event="hit", frame_index=t, p3_start=start, p3_end=end)


def peaks(*frames):
    prob = np.zeros(150)
    prob[list(frames)] = 0.95
    return prob


class NetRallyTests(unittest.TestCase):
    def test_earlier_peak_does_not_close_last_shot(self):
        events = [hit(50), hit(10)]
        faults = decode_net_faults(peaks(0, 22, 72, 100, 118), events=events)
        self.assertEqual([f["frame_index"] for f in faults], [22, 72, 100])
        self.assertEqual(faults[0]["hit_frame"], 10)
        self.assertIsNone(faults[1]["p3_end"])
        self.assertEqual(events, [hit(50), hit(10)])
        self.assertEqual(decode_net_faults(peaks(101), events=events), [])

    def test_last_hit_and_end_are_inclusive(self):
        for frame in (50, 61, 70):
            with self.subTest(frame=frame):
                faults = decode_net_faults(
                    peaks(10, frame, 83), events=[hit(10), hit(50)]
                )
                self.assertEqual([f["frame_index"] for f in faults], [10, frame])

    def test_overlapping_windows_do_not_duplicate_or_hide_next_rally(self):
        for before in ([], [65]):
            faults = decode_net_faults(
                peaks(*before, 92, 125), events=[hit(10), hit(84, 84, 110)]
            )
            self.assertEqual([f["frame_index"] for f in faults], before + [92])
            self.assertEqual(faults[-1]["hit_frame"], 84)

    def test_only_accepted_peaks_close_window(self):
        p = peaks(65, 78)
        p[66:78] = 0.65
        accepted = decode_net_faults(p, events=[hit(10)])
        self.assertEqual([f["frame_index"] for f in accepted], [78])
        with patch("infer.net_geometry.spatial_check", side_effect=lambda fs, *_: fs[1:]):
            faults = decode_net_faults(peaks(55, 90), events=[hit(10)], posts=np.zeros(9))
        self.assertEqual([f["frame_index"] for f in faults], [90])

    def test_extended_peak_does_not_modify_other_outputs(self):
        xyz = np.arange(450).reshape(150, 3)
        scores = np.zeros((150, 7))
        scores[:, 6] = peaks(0, 25, 76, 117)
        events = [hit(10), hit(50), dict(hit(70), event="bounce")]
        events[1]["is_volley"] = True
        with patch("infer.p3b.decode", side_effect=lambda *a, **kw: (None, [e.copy() for e in events])):
            base = decode(scores[:, :6], xyz, xyz, [], True)
            out = decode(scores, xyz, xyz, [], True)
        self.assertEqual([f["frame_index"] for f in out.pop("net_faults")], [25, 76])
        self.assertEqual(out.pop("net_fault_threshold"), 0.85)
        self.assertEqual(out, base)
        self.assertEqual(out["rallies"], [(10, 70)])
