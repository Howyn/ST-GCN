import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import eval_refiner as ev


class RefinerEvaluationTests(unittest.TestCase):
    def test_calibration_lock(self):
        train = dict(seed=2026, epochs=6, labels=[0] * 1200, dev=list(range(1200)),
                     weights=ev.SHA256, protocols=ev.PROTOCOLS)
        preds = dict(frozen=[[1] * 4] * 1200, reset=[[1] * 4] * 1200, mamba=[[0] * 4] * 1200)
        cal = dict(train, n=1200, selected_alpha=0.5, passed=True, predictions=preds)
        self.assertEqual(ev.check_calibration(train, cal), 0.5)
        for update in (dict(selected_alpha=0.75), dict(passed=False), dict(seed=2027)):
            with self.assertRaises(ValueError):
                ev.check_calibration(train, dict(cal, **update))

    def test_two_saved_baseline_files_and_id_check(self):
        samples = [(Path(f"{i}.skeleton"), i) for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            for part in (ev.CONDITIONS[:2], ev.CONDITIONS[2:]):
                path = Path(tmp) / f"{'_'.join(part)}_3_seed2026.json"
                data = dict(n=3, seed=2026, sha256=ev.SHA256, split_sha256=ev.TEST_IDS_SHA256,
                            ids=["0", "1", "2"], labels=[0, 1, 2],
                            protocols={k: ev.PROTOCOLS[k] for k in part},
                            predictions={k: [0, 1, 2] for k in part}, top1_pct={k: 100 for k in part})
                path.write_text(json.dumps(data))
            preds = ev.baseline_predictions(Path(tmp), samples, 2026)
            self.assertEqual(preds.tolist(), [[i] * 4 for i in range(3)])
            data["ids"].reverse()
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "ids"):
                ev.baseline_predictions(Path(tmp), samples, 2026)

    def test_effect_sizes_and_counts(self):
        baseline = [[0, 0, 1, 0], [1, 0, 1, 1]]
        full = [[0, 1, 0, 0], [1, 1, 1, 1]]
        result = ev.summarize(dict(frozen=baseline, reset=baseline, mamba=full), [0, 1])
        self.assertAlmostEqual(result["mamba_minus_pp"]["reset"]["mean_corrupted"], 100 / 6)
        self.assertEqual(result["paired"]["reset"]["gaussian"], dict(mamba_only=1, other_only=1))

    def test_resume_does_not_repeat_cached_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(run=Path(tmp), workers=0, device="cpu", seed=2026)
            samples = [(Path(str(i)), 0) for i in range(605)]
            nets = dict.fromkeys(("frozen", "mamba", "reset"))
            saved = torch.zeros(605, 4, dtype=torch.long)
            manifest = dict(alpha=0.5)
            state = dict(manifest=manifest, done=400, predictions={k: saved[:400].tolist() for k in nets},
                         errors_m={k: saved[:400].tolist() for k in nets})
            ev.write_json(args.run / "xsub_test.partial.json", state)
            classifier = torch.nn.Linear(3, 60)
            data = [(torch.zeros(4, 3, 1, 1, 1), 0)] * 205
            model = torch.nn.Sequential(torch.nn.Flatten(), classifier)
            with patch("eval_refiner.ProbeClips", return_value=data) as clips:
                result = ev.run_test(model, nets, samples, saved, args, manifest)
                clips.assert_called_once_with(samples[400:], 2026, False)
            self.assertEqual(result["excluding_pilot"]["n"], 5)
            self.assertEqual(result["summary"]["top1_pct"]["frozen"]["clean"], 100)
            self.assertEqual(len(result["predictions"]["mamba"]), 605)
            with self.assertRaisesRegex(ValueError, "settings changed"):
                ev.run_test(model, nets, samples, saved, args, dict(alpha=1.))
