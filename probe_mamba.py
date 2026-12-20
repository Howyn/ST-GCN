"""Paired Mamba-1 screen on NTU60 X-Sub training subjects only."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from net.mamba_probe import TemporalAdapter, classify, frozen_features
from ntu60_eval import (PROTOCOLS, RAW, ROOT, SHA256, WEIGHTS, Skeletons,
                        load_model, split_samples)


CONDITIONS = ("clean", "gaussian", "joint_block20", "frame_block20")
DEV_SUBJECTS = {13, 28}
TRAIN_HASH = "b1d2e8638615e0895033a908fa63655f061016272cfedca595d5ea530370cc55"


def select_samples(raw, seed, smoke):
    samples = split_samples(raw, training=True)
    ids = "\n".join(p.stem for p, _ in samples)
    if hashlib.sha256(ids.encode()).hexdigest() != TRAIN_HASH:
        raise ValueError(f"Expected the 40,091 NTU60 X-Sub training IDs, got {len(samples)}. Check {raw}")
    rng = np.random.default_rng(seed)
    train, dev = [], []
    for label in range(60):
        group = [item for item in samples if item[1] == label]
        rng.shuffle(group)
        held = [item for item in group if int(item[0].stem[9:12]) in DEV_SUBJECTS]
        fit = [item for item in group if int(item[0].stem[9:12]) not in DEV_SUBJECTS]
        train.extend(fit[:4 if smoke else 80])
        dev.extend(held[:1 if smoke else 20])
    return train, dev


class ProbeClips(Dataset):
    """One fixed condition per fit clip, all four on each development clip."""
    def __init__(self, samples, seed, train):
        self.samples = samples
        self.train = train
        self.views = ([Skeletons(samples, [c], seed) for c in CONDITIONS] if train
                      else [Skeletons(samples, CONDITIONS, seed)])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        data, label = self.views[index % len(self.views)][index]
        return np.stack(list(data.values())), label


@torch.no_grad()
def encode(model, clips, args):
    # Keep at most 16 skeletons in one backbone pass, including development views.
    views = 1 if clips.train else len(CONDITIONS)
    loader = DataLoader(clips, batch_size=16 // views, num_workers=args.workers,
                        pin_memory=args.device == "cuda")
    cache = None
    cursor = 0
    for i, (inputs, _) in enumerate(loader):
        x = inputs.flatten(0, 1).to(args.device, non_blocking=True)
        features = frozen_features(model, x)
        if cache is None:
            torch.testing.assert_close(classify(model, features[0]), model(x), rtol=0, atol=0)
            cache = [torch.empty((len(clips) * views, *f.shape[1:]), dtype=f.dtype)
                     for f in features]
        for dest, src in zip(cache, features):
            dest[cursor:cursor + len(x)].copy_(src)
        cursor += len(x)
        if i % 50 == 0 or i + 1 == len(loader):
            print(f"Encoded {cursor}/{len(clips) * views}", flush=True)
    labels = torch.tensor([label for _, label in clips.samples]).repeat_interleave(views)
    return (*cache, labels)


def batches(cache, order, device, batch_size=64):
    for indices in order.split(batch_size):
        yield tuple(t.index_select(0, indices).to(device) for t in cache)


@torch.no_grad()
def scores(model, adapter, dev, device):
    if adapter is not None:
        adapter.eval()
    correct = []
    for pooled, tokens, valid, labels in batches(dev, torch.arange(len(dev[-1])), device):
        if adapter is not None:
            pooled = adapter(pooled, tokens, valid)
        logits = classify(model, pooled)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite development logits")
        correct.append((logits.argmax(1) == labels).cpu())
    hits = torch.cat(correct).reshape(-1, len(CONDITIONS)).double()
    metrics = dict(zip(CONDITIONS, (100 * hits.mean(0)).tolist()))
    metrics["mean_corrupted"] = 100 * hits[:, 1:].mean().item()
    return metrics


def fit(model, train, dev, variant, args, epochs):
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    adapter = TemporalAdapter(reset=variant == "reset").to(args.device)
    params = [p for p in adapter.parameters() if p.requires_grad]
    print(f"{variant} trainable={sum(p.numel() for p in params)}")
    pooled, tokens, valid, _ = next(batches(dev, torch.arange(8), args.device))
    with torch.no_grad():
        init = adapter.eval()(pooled, tokens, valid)
        torch.testing.assert_close(init, pooled, rtol=0, atol=0)
    print(f"{variant} initial residual = 0 OK")
    decay = [p for p in params if p.ndim > 1 and p is not adapter.mixer.A_log]
    exempt = [p for p in params if p.ndim == 1 or p is adapter.mixer.A_log]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                             {"params": exempt, "weight_decay": 0.0}], lr=1e-3)
    total = epochs * math.ceil(len(train[-1]) / 64)
    warmup = max(1, round(0.1 * total))
    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        adapter.train()
        order = torch.randperm(len(train[-1]), generator=rng)
        losses = []
        for pooled, tokens, valid, labels in batches(train, order, args.device):
            step += 1
            progress = (step - warmup) / max(1, total - warmup)
            scale = step / warmup if step <= warmup else 0.55 + 0.45 * math.cos(math.pi * progress)
            for group in opt.param_groups:
                group["lr"] = 1e-3 * scale
            opt.zero_grad(set_to_none=True)
            logits = classify(model, adapter(pooled, tokens, valid))
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        metrics = scores(model, adapter, dev, args.device)
        history.append(metrics)
        print(f"{variant} epoch={epoch} loss={torch.stack(losses).mean().item():.4f}",
              {k: round(v, 3) for k, v in metrics.items()}, flush=True)
    # Both variants use the same predetermined final epoch, no best-of-run selection.
    torch.save(dict(adapter=adapter.state_dict(), variant=variant, backbone=SHA256,
                    seed=args.seed, epoch=epochs), args.output / f"{variant}.pt")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "work_dir/mamba_probe")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--smoke", action="store_true", help="240 fit clips, 60 dev clips, one epoch")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    args.output /= f"{'smoke' if args.smoke else 'screen'}_{args.seed}"
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    epochs = 1 if args.smoke else 6
    fit_ids, dev_ids = select_samples(args.raw, args.seed, args.smoke)
    print(f"TRAIN split only: fit={len(fit_ids)}, dev={len(dev_ids)}, subjects={sorted(DEV_SUBJECTS)}")
    model = load_model(args.weights).to(args.device).requires_grad_(False)
    train = encode(model, ProbeClips(fit_ids, args.seed, True), args)
    dev = encode(model, ProbeClips(dev_ids, args.seed, False), args)
    baseline = scores(model, None, dev, args.device)
    print("Frozen ST-GCN dev", baseline, flush=True)
    runs = {k: fit(model, train, dev, k, args, epochs) for k in ("reset", "mamba")}
    final = {k: v[-1] for k, v in runs.items()}
    final["frozen"] = baseline
    delta = {f"mamba_minus_{k}_pp": {c: final["mamba"][c] - final[k][c] for c in baseline}
             for k in ("reset", "frozen")}
    summary = dict(dev_pct=final, **delta)
    report = dict(summary=summary, history=runs, seed=args.seed, epochs=epochs,
                  torch=str(torch.__version__), numpy=np.__version__, weights=SHA256,
                  train_split_sha256=TRAIN_HASH, protocols={k: PROTOCOLS[k] for k in CONDITIONS},
                  fit=[[p.stem, CONDITIONS[i % len(CONDITIONS)]] for i, (p, _) in enumerate(fit_ids)],
                  dev=[p.stem for p, _ in dev_ids])
    (args.output / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
