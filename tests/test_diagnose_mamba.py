import tempfile
import unittest
from pathlib import Path

import torch

from diagnose_mamba import load_heads, predict, summarize
from net.mamba_probe import TemporalAdapter
from ntu60_eval import SHA256
from probe_mamba import CONDITIONS, scores


class DiagnosticTests(unittest.TestCase):
    def test_block7_checkpoint_is_separate_from_old_screen(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ("mamba", "reset"):
                head = TemporalAdapter(reset=name == "reset", block=7)
                torch.save(dict(adapter=head.state_dict(), variant=name, backbone=SHA256,
                                seed=2026, epoch=6, block=7), run / f"{name}.pt")
            report = dict(seed=2026, epochs=6, block=7)
            for head in load_heads(run, report, "cpu").values():
                self.assertEqual(head.down[1].in_features, 128)
            with self.assertRaisesRegex(ValueError, "disagree"):
                load_heads(run, dict(report, block=10), "cpu")

    def test_paired_changes_include_switches_between_two_wrong_labels(self):
        # Three gains, three losses, three wrong-to-wrong, unchanged clean.
        y = torch.zeros(12, dtype=torch.long)
        pred = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1], [0, 2, 2, 2]])
        alt = torch.tensor([[0, 1, 1, 1], [0, 0, 0, 0], [0, 1, 1, 1]])
        values = dict(mamba=pred, frozen=alt, history_off=alt, reset=pred)
        logits = {k: torch.nn.functional.one_hot(v, 60).float() for k, v in values.items()}
        acc = dict.fromkeys((*CONDITIONS, "mean_corrupted"), 100 / 3)
        acc["clean"] = 100.
        ref = dict.fromkeys(("mamba", "reset", "frozen"), acc)
        stats = summarize(logits, y, ref)["paired"]
        self.assertEqual(stats["all_corrupted"]["vs_history_off"], dict(
            top1_changed=9, mamba_only_correct=3, other_only_correct=3, delta_pp=0.))
        self.assertIsNone(stats["clean"]["history_to_adapter_logit_norm"])
        acc["clean"] = 50.
        with self.assertRaisesRegex(ValueError, "Replay mismatch"):
            summarize(logits, y, ref)

    def test_same_weights_without_history_and_original_screen_replay(self):
        torch.manual_seed(1)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ("mamba", "reset"):
                head = TemporalAdapter(reset=name == "reset")
                torch.nn.init.normal_(head.up.weight)
                torch.save(dict(adapter=head.state_dict(), variant=name, backbone=SHA256,
                                seed=2026, epoch=6), run / f"{name}.pt")
            heads = load_heads(run, {"seed": 2026, "epochs": 6}, "cpu")
        for a, b in zip(heads["mamba"].parameters(), heads["history_off"].parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        model = torch.nn.Module()
        model.fcn = torch.nn.Conv2d(256, 60, 1)
        dev = (torch.randn(12, 256), torch.randn(12, 2, 12, 256),
               torch.ones(12, 2, 12, dtype=torch.bool), torch.arange(3).repeat_interleave(4))
        ref = {k: scores(model, heads.get(k), dev, "cpu") for k in ("mamba", "reset", "frozen")}
        logits = predict(model, heads, dev, "cpu")
        stats = summarize(logits, dev[-1], ref)
        self.assertGreater(stats["paired"]["all_corrupted"]["history_to_adapter_logit_norm"], 0)
