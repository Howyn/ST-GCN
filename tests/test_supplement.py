import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import supplement as sup
from net.temporal_bilateral import bilateral_tracks, estimate_jitter
from ntu60_eval import fill_visible_mean, perturb, perturb_spec
from supplement_stats import METHODS, class_stats, paired_bootstrap, scores, seed_stats
from supplement_views import (FILLS, OTHER_LEVELS, STANDARD, Inference, Views, choose_bandwidth)


class SupplementTests(unittest.TestCase):
    def test_same_blocks_only_changes_fill(self):
        x = np.arange(3*75*25*2, dtype=np.float32).reshape(3, 75, 25, 2)+1
        x[:, 40:45, :, 1] = 0
        valid = x.any(axis=0)
        old = perturb(x, "clip", "joint_block20", 2026)
        hold, zero = [perturb_spec(x, "clip", s["protocol"], s["seed"]) for s in FILLS]
        mask = valid & ~zero.any(0)
        np.testing.assert_array_equal(old, fill_visible_mean(x, valid, mask))
        np.testing.assert_array_equal(hold[:, ~mask], x[:, ~mask])
        for t, v, m in zip(*np.where(mask)):
            good = np.flatnonzero(valid[:, v, m] & ~mask[:, v, m])
            source = max((j for j in good if j < t), default=good[0])
            np.testing.assert_array_equal(hold[:, t, v, m], x[:, source, v, m])

    def test_input_order_severity_padding(self):
        x = np.ones((3, 18, 25, 2), np.float32)
        with patch("supplement_views.read_xyz", return_value=x):
            views = Views([(Path("clip.skeleton"), 0)], STANDARD+OTHER_LEVELS)[0]
        self.assertFalse(views[:, :, 18:].any())
        for i, name in enumerate(sup.CONDITIONS[1:], 1):
            np.testing.assert_array_equal(views[i, :, :18], perturb(x, "clip", name, 2026))
        np.testing.assert_allclose((views[5]-views[0]), 3*(views[4]-views[0]), atol=4e-7)
        self.assertEqual([v["protocol"]["probability"] for v in OTHER_LEVELS[2:]],
                         [0.1, 0.3, 0.1, 0.3])

    def test_fixed_bandwidth_and_clean_selection(self):
        x = torch.randn(1, 3, 25, 4, 1)*0.02 + 2
        fixed = float(estimate_jitter(x)[0, 0]*3)
        with patch("net.temporal_bilateral.estimate_jitter", side_effect=AssertionError):
            y = bilateral_tracks(x, fixed_sigma_m=fixed)
        torch.testing.assert_close(y, bilateral_tracks(x))
        self.assertEqual(choose_bandwidth({1: 1155, 2: 1154, 3: 1149, 5: 1148}, 1161, 1200), 3)
        self.assertIsNone(choose_bandwidth({1: 1148}, 1161, 1200))

    def test_seeds_clean_std_ranking(self):
        tables = {}
        for i in range(3):
            p = {m: np.zeros((3, 4), int) for m in METHODS}
            p["a"][:i, 1] = 1
            tables[str(i)] = scores(p, np.zeros(3))
        stats = seed_stats(tables)
        self.assertAlmostEqual(stats["sample_std_pp"]["a"]["mean_corrupted"], 100/9)
        self.assertTrue(stats["unchanged"]["clean"])
        self.assertFalse(stats["unchanged"]["mean_corrupted"])

    def test_paired_bootstrap_keeps_view_pairs_and_cluster_sizes(self):
        labels = [0]*4
        ids = [f"S001C001P{i:03d}R001A001" for i in (1, 1, 1, 2)]
        p = {m: np.zeros((4, 4), int) for m in (*METHODS, "reset")}
        p["ab"][3, 0] = 1
        p["ab"][:, 1] = [1, 0, 0, 1]
        p["a"][:, 2] = [1, 0, 0, 1]
        result = paired_bootstrap(p, labels, ids, 500)
        self.assertEqual(result["subject_sizes"], {"001": 3, "002": 1})
        item = result["comparisons"]["ab_minus_a"]
        self.assertEqual(item["clean"]["delta_pp"], -25)
        self.assertEqual(item["clean"]["subject_ci95_pp"], [-100, 0])
        for key in ("sequence_ci95_pp", "subject_ci95_pp"):
            self.assertEqual(item["mean_corrupted"][key], [0, 0])

    def test_class_counts_and_signs(self):
        labels = np.arange(60)
        p = {m: np.repeat(labels[:, None], 4, axis=1) for m in METHODS}
        p["frozen"][:5, 2] += 1
        p["ab"][5:7, 1] += 1
        result = class_stats(p, labels)
        self.assertEqual(len(result["rows"]), 300)
        group = result["summary"]["mean_corrupted"]
        self.assertEqual([group[k] for k in ("improved", "declined", "tied")], [5, 2, 53])
        self.assertEqual(group["top3_gain"][0]["action"], "A001")
        self.assertAlmostEqual(group["top3_decline"][0]["ab_minus_frozen_pp"], -100/3)

    def test_resume_partial_and_immutable_summary(self):
        with tempfile.TemporaryDirectory() as td:
            args = SimpleNamespace(out=Path(td), workers=0, device="cpu")
            engine = Inference(None, None, args, "fake")
            samples = [(Path(str(i)), 0) for i in range(5)]
            data = torch.zeros((4, 2, 3, 1, 1, 1))
            with patch.object(engine, "loader", return_value=[data, data[:1]]), patch.object(
                    engine, "forward", return_value={"reset_b": torch.tensor([0, 1]*4)}) as fn:
                fn.side_effect = [{"reset_b": torch.tensor([0, 1]*4)}, {"reset_b": torch.tensor([1, 0])}]
                a = engine.run("pred", samples, FILLS, ["reset_b"])
            path = Path(td)/"cache/pred.json"
            state = sup.read(path)
            state["done"] = 4
            state["pred"]["reset_b"].pop()
            sup.write_json(path, state)
            with patch.object(engine, "loader", return_value=[data[:1]]) as dl, patch.object(
                    engine, "forward", return_value={"reset_b": torch.tensor([1, 0])}):
                b = engine.run("pred", samples, FILLS, ["reset_b"])
                dl.assert_called_once_with(samples[4:], FILLS)
            np.testing.assert_array_equal(a["reset_b"], b["reset_b"])
            with self.assertRaises(ValueError):
                engine.run("pred", samples, STANDARD, ["reset_b"])
            meta = dict(seed=2026, test_n=5)
            sup.run_stage("e11", meta, Path(td), lambda: dict(rows=[dict(level=0.1)]))
            sup.run_stage("e11", meta, Path(td), lambda: self.fail("unexpected recompute"))
            with (Path(td)/"e11.csv").open(encoding="utf-8-sig") as handle:
                self.assertEqual(next(csv.DictReader(handle))["level"], "0.1")
            self.assertEqual(json.loads((Path(td)/"e11.json").read_text())["meta"], meta)
            with self.assertRaises(ValueError):
                sup.run_stage("e11", dict(meta, seed=1), Path(td), lambda: None)
