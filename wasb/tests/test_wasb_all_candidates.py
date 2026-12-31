import unittest

import torch
from ball_detect.evaluation.heatmap_eval import evaluate
from ball_detect.evaluation.heatmap_metrics import BallMetrics, CandidateMetrics, merge_metrics
from ball_detect.evaluation.wasb_nonoverlap import localized, eligible
from ball_detect.evaluation.wasb_parallel import parallel_evaluate
from ball_detect.models.postprocessors.consensus import center_metrics


class TinyDataset:
    seq_len = 3
    start = -1
    _samples = [(0, 1), (0, 4)]
    _clips = [dict(labels=[(1, 12., 2.), (1, 12., 2.), (0, 0., 0.)] * 2,
                   usable=[True, True, True, True, False, False])]

    def __len__(self):
        return 2

    def get_eval_sample(self, i, cache=None):
        return torch.full((9, 8, 20), float(i)), None, None


class TinyModel(torch.nn.Module):
    def forward(self, x):
        maps = x.new_zeros((len(x), 3, 8, 20))
        maps[:, :, 2, 1] = .97
        maps[:, :, 2, 5] = .90
        maps[:, :, 2, 8] = .6    # 4 px from GT
        maps[:, :, 2, 12] = .501 # Only the fourth candidate is within 2 px.
        maps[:, :, 2, 17] = .5   # Exactly equal to threshold must be excluded.
        maps[x[:, 0, 0, 0] == 1] = .5
        return maps


class TestCandidateRecall(unittest.TestCase):
    def test_candidate_match_and_diagnostics(self):
        ds = TinyDataset()
        model = TinyModel().eval()
        kw = dict(normalize="rgb", mode="concomp", protocol="all", threshold=.5, traj_fly=True,
                  already_sigmoid=True, skip_unusable=True, batch_size=1, workers=0)
        a, b = [], []
        serial = evaluate(model, ds, "cpu", records_out=a, **kw)
        merged = parallel_evaluate(model, ds, "cpu", distributed=False, records_out=b, **kw)
        self.assertEqual(a, b)
        self.assertEqual(localized(serial), localized(merged))
        self.assertEqual(a[0]["pred"], (1., 2.))
        self.assertEqual(len(a[0]["candidates"]), 4)
        self.assertEqual(a[-1]["candidates"], ())
        s = localized(merged)
        self.assertEqual([s[k] for k in ("tp", "fp1", "fp2", "fn", "frames")], [2, 0, 1, 1, 4])
        self.assertEqual(s["top1"]["tp"], 0)
        self.assertEqual(s["top1"]["fp1"], 2)
        self.assertEqual(s["r4"], 2 / 3)
        self.assertEqual(s["r2"], 2 / 3)
        self.assertEqual(s["rmse"], 0.)
        self.assertEqual(s["neg_fp_rate"], 1.)
        self.assertEqual(s["candidate_count"], 12)
        self.assertEqual(s["multi_frames"], 3)
        self.assertEqual(s["candidate_p4"], 2 / 12)
        self.assertEqual(s["unmatched_candidates"], 10)
        old = evaluate(model, ds, "cpu", match_candidates=False, **kw)
        self.assertEqual(localized(old), s["top1"])
        raw, filled = center_metrics(a, 4.)
        self.assertEqual((raw.tp, filled.tp), (1, 1))
        no_index = evaluate(model, ds, "cpu", **dict(kw, traj_fly=False, skip_unusable=False))
        self.assertEqual(no_index.tp, 2)
        self.assertEqual(no_index.total, 6)

    def test_distance_thresholds_count_once_and_merge(self):
        a, b = CandidateMetrics(), CandidateMetrics()
        a.add_candidates(((9., 0.), (4., 0.), (4., 0.)), (0., 0.), True)
        b.add_candidates(((7., 0.), (2., 0.)), (0., 0.), True)
        b.add_candidates(((9., 0.), (4.01, 0.)), (0., 0.), True)
        b.add_candidates((), None, False)
        overall = localized(merge_metrics([a, b]))
        self.assertEqual(overall["candidate_count"], 7)
        self.assertEqual(overall["multi_frames"], 3)
        self.assertEqual(overall["r4"], 2 / 3)
        self.assertEqual(overall["r2"], 1 / 3)
        self.assertEqual(overall["top1_r4"], 0.)
        self.assertEqual(overall["recall"], overall["r4"])
        self.assertTrue(eligible(localized(a), {}))
        self.assertFalse(eligible(localized(a)["top1"], {}))
        with self.assertRaises(ValueError):
            merge_metrics([a, BallMetrics()])
        with self.assertRaises(ValueError):
            a.add_candidates(((1., 2.), (float("nan"), 2.)), (0., 0.), True)
