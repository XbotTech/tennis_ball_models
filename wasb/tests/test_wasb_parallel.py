"""Regression tests for WASB distributed evaluation and the local loss."""
from types import SimpleNamespace
import copy
import unittest

import numpy as np
import torch

from ball_detect.evaluation.wasb_parallel import batches_for_rank, ordered_records
from ball_detect.models.losses.recall import tversky_loss
from ball_detect.models.postprocessors.decode import decode_concomp
from ball_detect.models.postprocessors.consensus import center_metrics


class ParallelWasbTest(unittest.TestCase):
    def test_original_batch_boundaries(self):
        for size in [0, 1, 3, 7, 8, 9, 32, 33, 3384, 5615, 11571]:
            for world in [1, 2, 4, 8]:
                actual = sorted(b for r in range(world) for b in batches_for_rank(size, 8, r, world))
                self.assertEqual(actual, batches_for_rank(size, 8, 0, 1))

    @staticmethod
    def fixture():
        class Sequence:
            start = -1
            _samples = [(0, i) for i in range(1, 7)]
            _clips = [dict(usable=[False] + [True]*6 + [False], labels=[(1, 4., 5.)]*8)]
            def __len__(self):
                return len(self._samples)

        shards = []
        for rank in range(4):
            windows = [i for b in batches_for_rank(6, 2, rank, 4) for i in b]
            rows = [dict(clip=0, frame=i+j, j=j, gt_vis=True, gt=(4., 5.), conf=.9,
                         pred=None if (i == 2 and j == 1) else (4., 5.))
                    for i in windows for j in range(3) if 0 < i+j < 7]
            shards.append((windows, rows))
        return Sequence(), shards

    def test_mask_and_cross_rank_consensus(self):
        ds, shards = self.fixture()
        rec = ordered_records(ds, shards, 2)
        self.assertEqual(len(rec), 16)
        self.assertEqual([v['frame'] for v in rec if v['j'] == 1], list(range(1,7)))
        raw, filled = center_metrics(rec, 4)
        self.assertEqual((raw.fn, filled.tp), (1, 6))

    def test_fail_closed_on_missing_or_duplicate_data(self):
        ds, shards = self.fixture()
        for mutate in [lambda s: s[0][0].pop(), lambda s: s[1][0].append(1),
                       lambda s: s[2][1].pop(), lambda s: s[1][1].reverse(),
                       lambda s: s[2][1].append(s[2][1][0]),
                       lambda s: s[2][1][0].update(conf=float("nan")),
                       lambda s: s[1][1][0].update(gt=(40., 50.))]:
            corrupt = copy.deepcopy(shards)
            mutate(corrupt)
            with self.assertRaises(RuntimeError):
                ordered_records(ds, corrupt, 2)

    def test_exact_roi_decode(self):
        gen = np.random.default_rng(4)
        for n in [0, 1, 2, 5]:
            for _ in range(12):
                h = np.zeros((40, 64), dtype=np.float32)
                for j in range(n):
                    x, y = gen.integers([0,0], [64,40])
                    h[y:y+4, x:x+5] = .8
                self.assertEqual(decode_concomp(h), decode_concomp(h, compact=True))

    def test_local_tversky_value_and_gradient(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            y = torch.zeros(4, 3, 48, 64, device=device)
            for i in range(3):
                if i == 1:
                    y[0,0,:3,:4] = 1
                    y[2,2,-2:,-3:] = 1
                    y[1,1,12:20,25:28] = 1
                if i == 2:
                    y *= .35
                for dtype in [torch.float, torch.half]:
                    pred = torch.rand_like(y, dtype=dtype, requires_grad=True)
                    a,b = [tversky_loss(pred,y,.3,.7,window=33,batched=k) for k in (False,True)]
                    ga,gb = [torch.autograd.grad(v,pred)[0] for v in (a,b)]
                    torch.testing.assert_close(a,b,atol=2e-6,rtol=0.)
                    torch.testing.assert_close(ga,gb,atol=2e-6,rtol=2e-3)

    def test_training_tensor_parity(self):
        from pathlib import Path
        import random
        from tempfile import TemporaryDirectory
        import cv2
        from ball_detect.datasets.wasb import WasbDataset
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'frames').mkdir()
            rows = ["file name,visibility,x-coordinate,y-coordinate,usable"]
            gen = np.random.default_rng(11)
            for i in range(6):
                img = gen.integers(0, 256, size=(45, 71, 3), dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(root/'frames'/f'{i:04}.png'), img))
                rows.append(f'{i:04}.png,{i%2},40,23,1')
            (root/'Labels.csv').write_text('\n'.join(rows)+'\n')
            saved = random.getstate()
            try:
                for jitter in [0., 1.]:
                    for flip in [0., 1.]:
                        for hue in [0., .1]:
                            ds = WasbDataset([root], height=48, width=80, halfpixel=True,
                                             target_type='binary', target_radius=2.5,
                                             color_jitter={'p':jitter,'hue':hue},
                                             horizontal_flip_p=flip)
                            for i in range(len(ds)):
                                ds.fast_input = False
                                random.seed(i)
                                x,y = ds[i]
                                state = random.getstate()
                                ds.fast_input = True
                                random.seed(i)
                                a,b = ds[i]
                                self.assertEqual(random.getstate(),state)
                                self.assertTrue(torch.equal(x,a))
                                self.assertTrue(torch.equal(y,b))
            finally:
                random.setstate(saved)
