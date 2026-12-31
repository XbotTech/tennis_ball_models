import unittest
import numpy as np
from models.net_geometry import encode_posts, spatial_check, inputs


class PostTests(unittest.TestCase):
    def test_above(self):
        q = encode_posts([[10, 30], [90, 40]], [[10, 40], [90, 50]], [100, 100])
        x = np.tile([0.5, 0.13, 1.0], (10, 1))
        events = [dict(frame_index=0), dict(frame_index=9)]
        self.assertEqual(spatial_check(events, x, q), [])
        x[2, 1] = 0.34
        self.assertEqual(spatial_check(events, x, q), events[:1])
        x[7:, 2] = 0
        self.assertEqual(spatial_check(events, x, q), events)
        self.assertEqual(spatial_check(events, x, None), events)

    def test_missing(self):
        self.assertEqual(encode_posts(None, None, [1280, 720]).shape, (9,))
        q = encode_posts([[10, 30], [90, 40]], None, [100, 100])
        self.assertEqual(q[-1], 1)
        self.assertEqual(q[4:8].sum(), 0)
        with self.assertRaises(ValueError):
            encode_posts([[10, 30], [90, 40]], [[10, 20], [90, 50]], [100, 100])

    def test_both_models(self):
        from types import SimpleNamespace

        for width in [5, 9]:
            session = SimpleNamespace(
                get_inputs=lambda: [
                    SimpleNamespace(name="net_points", shape=["batch", width])
                ]
            )
            self.assertEqual(
                inputs(np.zeros((3, 256, 13)), session)["net_points"].shape, (3, width)
            )
