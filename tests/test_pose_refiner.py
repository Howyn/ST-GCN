import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from net.pose_refiner import PoseRefiner
from probe_refiner import TrainingWindows


class RefinerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.x = torch.randn(2, 3, 20, 25, 2)
        self.x[0, :, :, :, 1] = 0
        self.x[:, :, 8:11] = 0
        self.x[1, :, 14:] = 0
        self.net = PoseRefiner().eval()

    def test_zero_init_and_no_padding_or_slot_leakage(self):
        torch.testing.assert_close(self.net.refine(self.x), self.x, atol=0, rtol=0)
        torch.nn.init.normal_(self.net.head.weight)
        result = self.net.refine(self.x)
        self.assertFalse(result[0, :, :, :, 1].any())
        self.assertFalse(result[:, :, 8:11].any())
        self.assertFalse(result[1, :, 14:].any())
        other = self.x.clone()
        other[:, :, :8] *= 2
        other[:, :, :, :, 1] += 1
        # Different segment lengths change the convolution batch shape.
        self.net.double()
        original = self.net.refine(self.x.double())
        torch.testing.assert_close(self.net.refine(other.double())[:, :, 11:, :, 0],
                                   original[:, :, 11:, :, 0])
        torch.testing.assert_close(self.net.refine(self.x.double().flip(2)).flip(2), original)

    def test_recurrence_gradients_and_matched_control(self):
        torch.nn.init.normal_(self.net.head.weight)
        reset = PoseRefiner(reset=True)
        reset.load_state_dict(self.net.state_dict())
        xyz = torch.randn(4, 16, 3) * 0.02
        pos = torch.randn_like(xyz) * 0.3
        lengths = torch.tensor([16, 6, 1, 15])
        delta = self.net(xyz, pos, lengths)
        self.assertFalse(delta[1, 6:].any())
        delta.square().sum().backward()
        self.assertGreater(self.net.mixer.A_log.grad.abs().sum().item(), 0)
        self.assertFalse(reset.mixer.A_log.requires_grad)
        torch.testing.assert_close(delta[2], reset(xyz, pos, lengths)[2])

    def test_track_sampling_is_paired_and_uses_only_observed_inputs(self):
        raw = self.x[0].numpy()
        samples = [(Path("one.skeleton"), 1)] * 4
        fit = TrainingWindows(samples, 2026, 6)
        with patch("probe_refiner.read_xyz", return_value=raw):
            for condition in range(4):
                for a, b in zip(fit[condition], fit[condition]):
                    torch.testing.assert_close(a, b)
            self.assertFalse(fit[0][0][..., 6:].any())
        with patch("probe_refiner.perturb", return_value=raw):
            with patch("probe_refiner.read_xyz", return_value=raw):
                first = fit[1][0]
            with patch("probe_refiner.read_xyz", return_value=np.ones_like(raw)):
                second = fit[1][0]
            torch.testing.assert_close(first[..., :6], second[..., :6])
            self.assertFalse(torch.equal(first[..., 6:], second[..., 6:]))
