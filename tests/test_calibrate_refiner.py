import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from calibrate_refiner import choose_alpha, passes_screen, select_on_clean
from probe_refiner import apply_correction


class CalibrationTests(unittest.TestCase):
    def test_largest_clean_feasible_alpha_and_stop(self):
        hits = {0.75: 1148, 0.5: 1149, 0.25: 1160}
        self.assertEqual(choose_alpha(hits, 1161, 1200), 0.5)
        self.assertIsNone(choose_alpha(dict.fromkeys(hits, 1148), 1161, 1200))

    def test_endpoint_and_midpoint(self):
        original = torch.tensor([1., 0., 2.])
        refined = torch.tensor([3., 0., 0.])
        for alpha, expected in [(0., original), (0.5, torch.tensor([2., 0., 1.])), (1., refined)]:
            torch.testing.assert_close(apply_correction(original, refined, alpha), expected)

    def test_selection_requests_only_clean_and_rejects_changed_predictions(self):
        observed = torch.tensor([1., 0.])
        refiner = SimpleNamespace(refine=lambda x: x.flip(1))
        nets = dict(frozen=None, reset=refiner, mamba=refiner)
        report = dict(labels=[0], predictions=dict(frozen=[[0]], mamba=[[1]], reset=[[1]]))
        args = SimpleNamespace(workers=0, seed=2026, device="cpu")
        with patch("calibrate_refiner.Skeletons", return_value=[({"clean": observed}, 0)]) as data:
            alpha, _ = select_on_clean(torch.nn.Identity(), nets, [0], args, report)
            data.assert_called_once_with([0], ["clean"], 2026)
            self.assertEqual(alpha, 0.5)
            report["predictions"]["reset"] = [[0]]
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                select_on_clean(torch.nn.Identity(), nets, [0], args, report)

    def test_screen_boundaries_are_inclusive(self):
        labels = [0] * 1200
        frozen = torch.ones(1200, 4, dtype=torch.long)
        frozen[:, 0] = 0
        mamba = frozen.clone()
        mamba[:12, 0] = 1
        mamba[:18, 1] = 0
        predictions = dict(frozen=frozen.tolist(), reset=frozen.tolist(), mamba=mamba.tolist())
        self.assertTrue(passes_screen(predictions, labels))
        predictions["mamba"][0][1] = 1
        self.assertFalse(passes_screen(predictions, labels))
        predictions["mamba"][0][1] = 0
        predictions["mamba"][12][0] = 1
        self.assertFalse(passes_screen(predictions, labels))
