import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import eval_bilateral as ev
from eval_refiner import write_json


class BilateralEvaluationTests(unittest.TestCase):
    def test_screen_lock(self):
        y = [0] * 1200
        report = dict(seed=2026, epochs=6, labels=y, dev=list(range(1200)),
                      weights=ev.SHA256, protocols={})
        wrong, right = [[1] * 4] * 1200, [[0] * 4] * 1200
        a = [[0, 1, 0, 0]] * 1200
        cal = dict(report, n=1200, selected_alpha=0.5, passed=True,
                   predictions=dict(frozen=wrong, reset=wrong, mamba=a))
        pred = dict(frozen=wrong, a=a, b=wrong, ab=right)
        screen = dict(report, ids=report["dev"], conditions=list(ev.CONDITIONS), alpha=0.5,
                      predictions=pred, summary=ev.summarize(pred, y), filter=ev.BILATERAL_SPEC)
        self.assertEqual(ev.check_screen(report, cal, screen), 0.5)
        for update in (dict(filter="sg5"), dict(alpha=1.0), dict(predictions=dict(pred, ab=a)),
                       dict(predictions=dict(pred, a=wrong)), dict(predictions=dict(pred, b=[[60]*4]*1200))):
            with self.assertRaises(ValueError):
                ev.check_screen(report, cal, dict(screen, **update))

    def test_cache_rejects_changed_predictions_settings_and_order(self):
        samples = [(Path(str(i)), i) for i in range(2)]
        preds = dict(frozen=[[0]*4]*2, mamba=[[1]*4]*2, reset=[[0]*4]*2)
        settings = dict(seed=2026, refiners={"mamba": "original"})
        data = dict(manifest=settings, done=2, ids=["0", "1"], labels=[0, 1],
                    predictions=preds, summary=ev.refiner_summary(preds, [0, 1]))
        cached = ev.cached_predictions(data, samples, settings)
        self.assertEqual(cached["a"].tolist(), preds["mamba"])
        with self.assertRaisesRegex(ValueError, "refiners"):
            ev.cached_predictions(data, samples, dict(settings, refiners={}))
        with self.assertRaisesRegex(ValueError, "IDs"):
            ev.cached_predictions(data, samples[::-1], settings)
        preds["mamba"] = [[0]*4, [1]*4]
        with self.assertRaisesRegex(ValueError, "summary"):
            ev.cached_predictions(data, samples, settings)

    def test_resume_cache_and_pairing(self):
        samples = [(Path(str(i)), 0) for i in range(605)]
        saved = torch.zeros(605, 4, dtype=torch.long)
        cached = dict(frozen=saved.clone(), a=saved.clone())
        cached["a"][400:, 1] = 1
        manifest = dict(alpha=0.5, filter=ev.BILATERAL_SPEC)
        partial = dict(manifest=manifest, done=400,
                       predictions={k: saved[:400].tolist() for k in ev.VARIANTS},
                       errors_m={k: saved[:400].tolist() for k in ev.VARIANTS})
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(run=Path(tmp), workers=0, device="cpu", seed=2026)
            write_json(args.run / "bilateral_xsub.partial.json", partial)
            model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(15, 60))
            with torch.no_grad():
                model[1].weight.zero_()
                model[1].bias.zero_()
            refiner = SimpleNamespace(refine=lambda x: x)
            data = [(torch.ones(4, 3, 5, 1, 1), 0)] * 205
            with patch("eval_refiner.ProbeClips", return_value=data) as clips:
                result = ev.run_test(model, refiner, samples, cached, args, manifest)
                clips.assert_called_once_with(samples[400:], 2026, False)
                self.assertEqual(result["excluding_pilot"]["n"], 5)
                summary = result["summary"]
                self.assertEqual(summary["paired"]["a"]["gaussian"], dict(ab_only=205, other_only=0))
                self.assertAlmostEqual(summary["ab_minus_pp"]["a"]["mean_corrupted"], 100*205/1815)
                self.assertFalse(summary["checks"]["mean_gain_vs_b_ge_half_pp"])
                self.assertFalse((args.run / "xsub_test.json").exists())
                self.assertEqual(ev.run_test(model, refiner, samples, cached, args, manifest), result)
                clips.assert_called_once()
                with self.assertRaisesRegex(ValueError, "settings changed"):
                    ev.run_test(model, refiner, samples, cached, args, dict(manifest, alpha=1.0))
