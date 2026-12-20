"""Paired Mamba-1 screen on NTU60 X-Sub training subjects only."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_mamba import diagnose
from net.mamba_probe import BLOCK_CHANNELS, TemporalAdapter, classify
from ntu60_eval import PROTOCOLS, RAW, ROOT, SHA256, WEIGHTS, load_model
from probe_data import (CONDITIONS, DEV_SUBJECTS, TRAIN_HASH, ProbeClips, batches,
                        encode, select_samples)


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
    adapter = TemporalAdapter(reset=variant == "reset", block=args.block).to(args.device)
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
                    seed=args.seed, epoch=epochs, block=args.block), args.output / f"{variant}.pt")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "work_dir/mamba_probe")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--block", choices=sorted(BLOCK_CHANNELS), type=int, default=10,
                        help="ST-GCN feature source for both adapters (base path always uses 10)")
    parser.add_argument("--diagnose", action="store_true", help="Reuse dev features for history ablation")
    parser.add_argument("--smoke", action="store_true", help="240 fit clips, 60 dev clips, one epoch")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    tag = f"{'smoke' if args.smoke else 'screen'}_{args.seed}"
    args.output /= tag if args.block == 10 else f"{tag}_block{args.block}"
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    epochs = 1 if args.smoke else 6
    fit_ids, dev_ids = select_samples(args.raw, args.seed, args.smoke)
    manifest = dict(seed=args.seed, epochs=epochs, weights=SHA256,
                    train_split_sha256=TRAIN_HASH, protocols={k: PROTOCOLS[k] for k in CONDITIONS},
                    fit=[[p.stem, CONDITIONS[i % len(CONDITIONS)]] for i, (p, _) in enumerate(fit_ids)],
                    dev=[p.stem for p, _ in dev_ids])
    old = args.output.parent / tag / "results.json"
    if args.block == 7 and old.is_file():
        previous = json.loads(old.read_text())
        for key, value in manifest.items():
            if previous[key] != value:
                raise ValueError(f"Mismatch with block 10 screen: {key}")
        print("Block 10 sample IDs, training views and protocol settings matched.")
    print(f"TRAIN split only: fit={len(fit_ids)}, dev={len(dev_ids)}, subjects={sorted(DEV_SUBJECTS)}")
    model = load_model(args.weights).to(args.device).requires_grad_(False)
    train = encode(model, ProbeClips(fit_ids, args.seed, True), args)
    dev = encode(model, ProbeClips(dev_ids, args.seed, False), args)
    print(f"Block {args.block} train tokens: {tuple(train[1].shape)}")
    baseline = scores(model, None, dev, args.device)
    print("Frozen ST-GCN dev", baseline, flush=True)
    runs = {k: fit(model, train, dev, k, args, epochs) for k in ("reset", "mamba")}
    final = {k: v[-1] for k, v in runs.items()}
    final["frozen"] = baseline
    delta = {f"mamba_minus_{k}_pp": {c: final["mamba"][c] - final[k][c] for c in baseline}
             for k in ("reset", "frozen")}
    summary = dict(dev_pct=final, **delta)
    report = dict(summary=summary, history=runs, block=args.block, **manifest,
                  torch=str(torch.__version__), numpy=np.__version__)
    (args.output / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved {args.output}")
    if args.diagnose:
        diagnose(args.output, report, model, dev, args.device)


if __name__ == "__main__":
    main()
