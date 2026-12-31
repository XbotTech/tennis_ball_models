import copy
import unittest

from ball_detect.datasets.wasb import WasbDataset
from ball_detect.evaluation.heatmap_metrics import BallMetrics
from ball_detect.evaluation.wasb_nonoverlap import make_windows, eligible, localized, summarize
from ball_detect.evaluation.wasb_parallel import ordered_records, batches_for_rank


class NonOverlap(unittest.TestCase):
    def fixture(self):
        ds = WasbDataset([], seq_len=3, input_context=1)
        for ci, ids in enumerate(([0,1,2,3,4,5,6,7,8,12,13,14,15], [8,9,10])):
            clip = dict(frames=[f"c{ci}/{j:04}.png" for j in ids],
                        labels=[(int(j!=4),1.,2.) for j in ids],
                        usable=[j!=7 for j in ids])
            ds._clips.append(clip)
            ds._samples.extend((ci, i) for i in range(1, len(ids)-1))
        return ds

    def test_exact_windows_and_boundaries(self):
        base = self.fixture()
        seen = set()
        ds = make_windows(base,5,seen)
        self.assertEqual((base.seq_len,base.start,base.input_context),(3,-1,1))
        self.assertEqual((ds.seq_len,ds.start,ds.input_context),(5,-2,0))
        self.assertEqual((len(ds),ds.real_count,ds.negative_count),(5,11,1))
        self.assertEqual([sum(c["usable"]) for c in ds._clips],[6,1,3,1])
        self.assertEqual(ds._clips[0]["frames"][-5:],["c0/0006.png"]*5)
        self.assertEqual(ds._clips[0]["usable"][-5:],[True]+[False]*4)
        with self.assertRaises(ValueError):
            make_windows(base,5,seen)
        for n in (3,5,7):
            d = make_windows(base,n)
            actual = [clip["frames"][i] for clip in d._clips
                      for i,real in enumerate(clip["usable"]) if real]
            self.assertEqual(actual,[base._clips[c]["frames"][i] for c,i in base._samples
                                     if base._clips[c]["usable"][i]])

    def test_shards_and_padding(self):
        for n in (3,5,7):
            ds = make_windows(self.fixture(),n)
            shards = []
            for rank in range(4):
                ids = [k for b in batches_for_rank(len(ds),2,rank,4) for k in b]
                rec = []
                for idx in ids:
                    ci,mid = ds._samples[idx]
                    clip = ds._clips[ci]
                    for j in range(n):
                        i = mid + ds.start + j
                        if not clip["usable"][i]:
                            continue
                        v,x,y = clip["labels"][i]
                        rec.append(dict(clip=ci, frame=i, j=j, pred=None, conf=0.,
                                        gt_vis=bool(v),gt=(x,y) if v else None))
                shards.append((ids,rec))
            rows = ordered_records(ds,shards,2)
            self.assertEqual(len(set((r["clip"],r["frame"]) for r in rows)),11)
            broken = copy.deepcopy(shards)
            broken[0][1].pop()
            with self.assertRaises(RuntimeError):
                ordered_records(ds,broken,2)
            shards[0][1][0]["j"] = n-1
            with self.assertRaises(RuntimeError):
                ordered_records(ds,shards,2)

    def test_strict_counts_and_gates(self):
        m = BallMetrics(tolerance=4.)
        for x in (2.,4.,5.,None):
            m.add((x,0.) if x else None,x is not None,(0.,0.),True)
        m.add((0.,1.),True,None,False)
        out = localized(m)
        self.assertEqual([out[k] for k in ("p4","r4","f1_at_4","p2","r2","f1_at_2")],
                         [.5,.5,.5,.25,.25,.25])
        self.assertFalse(eligible(out,{}))
        self.assertTrue(eligible(dict(out,p4=.98,neg_fp_rate=.1),{}))
        self.assertFalse(eligible(dict(out,p4=.979,neg_fp_rate=0),{}))
        self.assertFalse(eligible(dict(out,p4=1,neg_fp_rate=.101),{}))
        ds = make_windows(self.fixture(),5)
        with self.assertRaises(RuntimeError):
            summarize({"s":ds},{"s":m},{"s":m})
