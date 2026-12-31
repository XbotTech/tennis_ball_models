"""Both event orders use the reviewed first contact as the target."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from netfault_features import selected
from net_contact import physical_label


class ContactOrder(unittest.TestCase):
    def test_order_does_not_filter_windows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val"):
                filename = root / (split + "_windows.npz")
                np.savez(filename, id=["early", "late", "negative"],
                         after_bounce=[False, True, False],
                         contact=[[1, 0], [0, 1], [0, 0]])
                a = selected(root, split)
                self.assertEqual(list(a["id"]), ["early", "late", "negative"])
                self.assertEqual(int(a["contact"].sum()), 2)

    def test_physical_contact_after_bounce(self):
        for b in [183, 186, 191]:
            r = dict(id="i", video_id="v", rally_id="r", split="train",
                     review="net", net_fault=1, bounce_frame=b, after_bounce=b<186)
            label = physical_label(r, {"net_frame": 186})
            self.assertTrue(label["contact_frame_usable"])
            self.assertEqual(label["first_contact"], 186)
            self.assertEqual(label["bounce_frame"], b)
            self.assertEqual(label["after_bounce"], b < 186)
