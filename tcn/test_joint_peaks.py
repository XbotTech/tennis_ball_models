import unittest

from models.p3b import suppress_duplicate_events


class TestJointPeaks(unittest.TestCase):
    def test_peaks_and_endpoints(self):
        events = [
            {
                "frame_index": t,
                "event": kind,
                "score": score,
                "p3_start": 0,
                "p3_end": 60,
            }
            for t, kind, score in [
                (0, "hit", 0.3),
                (5, "hit", 0.9),
                (21, "bounce", 0.6),
                (31, "bounce", 0.95),
                (33, "hit", 0.99),
                (37, "bounce", 0.8),
                (57, "hit", 0.9),
                (60, "hit", 0.1),
            ]
        ]
        result = suppress_duplicate_events(events, [(0, 60)], 10)
        self.assertEqual([e["frame_index"] for e in result], [0, 5, 31, 33, 37, 57, 60])
