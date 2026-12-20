import math
import unittest

import torch

from net.sg_filter import smooth_tracks
from net.temporal_bilateral import bilateral_tracks, estimate_jitter


class TestBilateral(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(2026)
        self.x = 2.0 + 0.02 * torch.randn(2, 3, 100, 25, 2, generator=rng)

    def test_noise_scale_and_reduction(self):
        scale = estimate_jitter(self.x)
        self.assertEqual(scale.shape, (2, 2))
        self.assertTrue(((scale > 0.018) & (scale < 0.022)).all())
        y = bilateral_tracks(self.x)
        self.assertLess((y - 2).square().mean(), (self.x - 2).square().mean())
        torch.testing.assert_close(y[:, :, :2], self.x[:, :, :2])
        torch.testing.assert_close(y[:, :, -2:], self.x[:, :, -2:])

    def test_matches_scalar_reference(self):
        x = self.x[:1, :, :5, :1, :1].double()
        track = x[0, :, :, 0, 0].T.tolist()
        d2 = [abs(track[t-1][c] + track[t+1][c] - 2 * track[t][c])
              for t in range(1, 4) for c in range(3)]
        sigma = 3 * sorted(d2)[4] / (math.sqrt(6) * 0.6744897501960817)
        w = [math.exp(-0.5 * (((i-2)/1.5)**2 + (math.dist(p, track[2])/sigma)**2))
             for i, p in enumerate(track)]
        expected = [sum(p[c]*v for p, v in zip(track, w)) / sum(w) for c in range(3)]
        torch.testing.assert_close(bilateral_tracks(x)[0, :, 2, 0, 0], x.new_tensor(expected))

    def test_independent_views_and_slots(self):
        y = bilateral_tracks(self.x)
        single = bilateral_tracks(self.x[:1, :, :, :, :1])
        torch.testing.assert_close(y[:1, :, :, :, :1], single)

    def test_padding_gaps_short_and_constant_tracks(self):
        x = self.x
        x[:, :, :, :, 1] = 0
        x[:, :, 10, 0, 0] = 0
        x[:, :, 60:] = 0
        y = bilateral_tracks(x)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y[..., 1], x[..., 1])
        torch.testing.assert_close(y[:, :, 8:13, 0, 0], x[:, :, 8:13, 0, 0])
        torch.testing.assert_close(y[:, :, 58:], x[:, :, 58:])
        torch.testing.assert_close(bilateral_tracks(x[:, :, :4]), x[:, :, :4])
        flat = torch.ones_like(x)
        torch.testing.assert_close(bilateral_tracks(flat), flat)

    def test_step_with_background_jitter(self):
        x = self.x
        x[:, :, :, 0, :] = 2.0
        x[:, 0, 50:, 0, :] += 0.6
        y = bilateral_tracks(x)
        torch.testing.assert_close(y[:, :, :, 0], x[:, :, :, 0])
        self.assertGreater((smooth_tracks(x) - x)[:, :, :, 0].abs().max().item(), 0.1)
