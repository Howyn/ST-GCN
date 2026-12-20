"""Locked input variants and resumable paired forward passes for E7-E11."""
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from eval_refiner import write_json
from net.temporal_bilateral import bilateral_tracks, estimate_jitter
from ntu60_eval import PROTOCOLS, perturb_spec, read_xyz
from probe_data import CONDITIONS
from probe_refiner import apply_correction


def view(condition, seed=2026, **changes):
    return dict(condition=condition, seed=seed, protocol=dict(PROTOCOLS[condition], **changes))


STANDARD = [view(c) for c in CONDITIONS]
FILLS = [view("joint_block20", fill=fill) for fill in ("joint_previous", "zero")]
OTHER_SEEDS = [view(c, seed) for seed in (2027, 2028) for c in CONDITIONS[1:]]
STRENGTHS = {"gaussian": (0.01, 0.02, 0.03),
             "joint_block20": (0.1, 0.2, 0.3), "frame_block20": (0.1, 0.2, 0.3)}


def severity(c, level):
    if c == "gaussian":
        return view(c, std_m=level)
    item = view(c, probability=level)
    # Counts come from Bernoulli draws at the new rate, not from the 20% run.
    item["protocol"].pop("match_counts")
    return item


OTHER_LEVELS = [severity(c, levels[i]) for c, levels in STRENGTHS.items() for i in (0, 2)]


class Views(Dataset):
    def __init__(self, samples, specs):
        self.samples = samples
        self.specs = specs

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, _ = self.samples[index]
        x = read_xyz(path)
        data = np.zeros((len(self.specs), 3, 300, 25, 2), dtype=np.float32)
        for i, item in enumerate(self.specs):
            spec = item["protocol"]
            out = x if spec["kind"] == "clean" else perturb_spec(x, path.stem, spec, item["seed"])
            data[i, :, :x.shape[1]] = out
        return data


def choose_bandwidth(counts, baseline, n):
    # As in choose_alpha, select the largest candidate meeting the clean tolerance.
    eligible = [k for k, correct in counts.items() if (baseline-correct)*100 <= n]
    return max(eligible) if eligible else None


class Inference:
    def __init__(self, model, nets, args, fingerprint):
        self.model, self.nets = model, nets
        self.args, self.fingerprint = args, fingerprint

    def repair(self, x, variant="mamba"):
        return apply_correction(x, self.nets[variant].refine(x), 0.5)

    def loader(self, samples, specs):
        return DataLoader(Views(samples, specs), batch_size=4, num_workers=self.args.workers,
                          pin_memory=self.args.device == "cuda")

    @torch.no_grad()
    def dev_scale(self, dev):
        scales = []
        for batch in self.loader(dev, STANDARD[:1]):
            repaired = self.repair(batch[:, 0].to(self.args.device))
            s = estimate_jitter(repaired)
            # One estimate per occupied clip/person slot. Empty second slots are not samples.
            valid = repaired.ne(0).any(1).unfold(1, 3, 1).all(-1).any((1, 2))
            scales.extend(s[valid].cpu().tolist())
        median = float(np.median(scales))
        if not np.isfinite(median) or median <= 0:
            raise ValueError("No usable global development scale")
        return median, len(scales)

    def forward(self, x, names, fixed):
        a = self.repair(x) if any(m in ("a", "ab") or m.startswith("af") for m in names) else None
        pred = {}
        for name in names:
            if name == "reset_b":
                y = bilateral_tracks(self.repair(x, "reset"))
            elif name in fixed:
                y = bilateral_tracks(a if name.startswith("af") else x, fixed_sigma_m=fixed[name])
            else:
                y = a if name in ("a", "ab") else x
                if name in ("b", "ab"):
                    y = bilateral_tracks(y)
                elif name not in ("a", "frozen"):
                    raise ValueError(name)
            logits = self.model(y)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite logits: {name}")
            pred[name] = logits.argmax(1).cpu()
        return pred

    @torch.no_grad()
    def run(self, key, samples, specs, names, fixed=None):
        fixed = fixed or {}
        path = self.args.out / "cache" / (key + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        n = len(samples)
        expected = dict(fingerprint=self.fingerprint, ids=[p.stem for p, _ in samples],
                        specs=specs, names=list(names), fixed=fixed)
        state = dict(meta=expected, done=0, pred={m: [] for m in names})
        if path.exists():
            state = json.loads(path.read_text())
            if state["meta"] != expected:
                raise ValueError(f"Different run in {path}")
            print(f"{key}: resumed at {state['done']}/{n}", flush=True)
        start = state["done"]
        if not 0 <= start <= n or any(len(state["pred"][m]) != start for m in names):
            raise ValueError(f"Bad prediction cache: {path}")
        if start < n:
            for batch in self.loader(samples[start:], specs):
                # Limit each forward to <=16 clips including all perturbed views.
                cols = {m: [] for m in names}
                for group in batch.split(4, dim=1):
                    preds = self.forward(group.flatten(0, 1).to(self.args.device), names, fixed)
                    for m in names:
                        cols[m].append(preds[m].view(len(batch), -1))
                for m in names:
                    state["pred"][m].extend(torch.cat(cols[m], dim=1).tolist())
                state["done"] += len(batch)
                if state["done"] % 400 == 0 or state["done"] == n:
                    write_json(path, state)
                    print(f"{key}: {state['done']}/{n}", flush=True)
        result = {m: np.asarray(state["pred"][m]) for m in names}
        for m, arr in result.items():
            if (arr.shape != (n, len(specs)) or arr.dtype.kind not in "iu"
                    or arr.min() < 0 or arr.max() >= 60):
                raise ValueError(f"Invalid {m} rows in {path}")
        return result
