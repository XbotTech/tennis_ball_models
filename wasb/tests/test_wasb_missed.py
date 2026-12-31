import unittest
import torch
from ball_detect.models.losses.wasb_distill import missed_targets, missed_penalty


class Guide(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.logit(p))

    def forward(self, x):
        return {0: self.logits}


class TestPositiveMiss(unittest.TestCase):
    def test_selection_and_foreground_gradients(self):
        target = torch.zeros(2, 5, 12, 12)
        target[:, :4, 4:7, 4:7] = 1
        target[1, 4] = -1
        a = torch.full_like(target, .01)
        a[:, :, 5, 5] = .95
        a[0, 1, 0, 0] = .7  # ambiguous teacher
        a[0, 2, 5, 5] = .5
        a[0, 3, 3, 3] = .99  # outside disk
        b = torch.full_like(target, .02)
        b[0, :2, 5, 5] = .75
        teachers = [Guide(a), Guide(b)]
        student = torch.full_like(target, .2)
        student[1, 0, 5, 5] = .51
        student[1, 1, 0, 0] = .7  # wrong location, but not a non-detection
        student[1, 2, 5, 5] = .5
        student.requires_grad_()
        soft, keep = missed_targets(teachers, None, target, student)
        self.assertEqual(keep.tolist(), [[True, True, False, False, False],
                                         [False, False, True, True, False]])
        torch.testing.assert_close(soft[0, 0], (.95**4*a[0, 0]+.75**4*b[0, 0])/(.95**4+.75**4))
        torch.testing.assert_close(soft[0, 1], b[0, 1])
        missed_penalty(student, soft, target, keep).backward()
        self.assertTrue(all(t.logits.grad is None for t in teachers))
        self.assertTrue(torch.equal(student.grad[:, :, 5, 5] < 0, keep))
        self.assertEqual(student.grad.count_nonzero(), 4)
        self.assertTrue((student.grad <= 0).all())

    def test_no_hit_is_differentiable_zero(self):
        for value in (-1., 0., 1.):
            target = torch.full((2, 5, 6, 6), value)
            student = torch.full_like(target, .1, requires_grad=True)
            soft, keep = missed_targets([Guide(student.detach())], None, target, student)
            loss = missed_penalty(student, soft, target, keep)
            loss.backward()
            self.assertEqual(loss.item(), 0)
            self.assertEqual(student.grad.count_nonzero(), 0)
