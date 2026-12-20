import unittest

import torch

from net.sg_filter import smooth_tracks
from probe_sg import summarize


class TestSG(unittest.TestCase):
    def test_impulse_on_track_with_zero_coordinate(self):
        x = torch.zeros(1, 3, 9, 1, 2)
        x[:, 2, :, :, 0] = 2
        x[0, 0, 4, 0, 0] = 1
        expected = x.clone()
        expected[0, 0, 2:7, 0, 0] = torch.tensor([-3, 12, 17, 12, -3]) / 35
        torch.testing.assert_close(smooth_tracks(x), expected)
        self.assertEqual(x[0, 0, 4, 0, 0].item(), 1)

    def test_quadratic_and_boundaries(self):
        t = torch.arange(10, dtype=torch.float)
        x = torch.stack((t**2, t, torch.ones_like(t))).view(1, 3, 10, 1, 1)
        torch.testing.assert_close(smooth_tracks(x), x)
        x[:, :, 0] = 8
        x[:, :, -1] = 3
        result = smooth_tracks(x)
        torch.testing.assert_close(result[:, :, :2], x[:, :, :2])
        torch.testing.assert_close(result[:, :, -2:], x[:, :, -2:])

    def test_gaps_padding_and_short_tracks(self):
        x = torch.ones(1, 3, 9, 1, 2)
        x[:, :, 3] = 8
        x[:, :, 4, :, 0] = 0  # No valid window in slot 0.
        x[:, :, 5:, :, 1] = 0  # One valid window in slot 1.
        expected = x.clone()
        expected[:, :, 2, :, 1] += 7 * 12 / 35
        torch.testing.assert_close(smooth_tracks(x), expected)
        torch.testing.assert_close(smooth_tracks(x[:, :, :4]), x[:, :, :4])

    def test_screen_inclusive_thresholds(self):
        labels = [0] * 200
        preds = {k: [[0, 1, 0, 0] for _ in labels] for k in ("frozen", "a", "b", "ab")}
        for i in range(5):
            preds["ab"][i][1] = 0
        for i in range(2):
            preds["ab"][i][0] = preds["ab"][i][2] = 1
        result = summarize(preds, labels)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["ab_minus_pp"]["a"]["mean_corrupted"], 0.5)
        preds["b"][0][1] = 0
        self.assertFalse(summarize(preds, labels)["passed"])
        preds["ab"][2][0] = preds["ab"][2][2] = 1
        checks = summarize(preds, labels)["checks"]
        self.assertFalse(checks["clean_loss_vs_frozen_le_1pp"])
        self.assertFalse(checks["joint_loss_vs_a_le_1pp"])
        self.assertFalse(checks["mean_gain_vs_a_ge_half_pp"])
        preds["a"] = preds["ab"]
        self.assertFalse(summarize(preds, labels)["checks"]["gaussian_gain_vs_a"])
