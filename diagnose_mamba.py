"""Evaluate saved probe heads, including a same-weights history ablation."""
import argparse
import json
from pathlib import Path

import torch

from net.mamba_probe import TemporalAdapter, classify
from ntu60_eval import PROTOCOLS, RAW, ROOT, SHA256, WEIGHTS, load_model
from probe_data import CONDITIONS, TRAIN_HASH, ProbeClips, batches, encode, select_samples


def load_heads(run, report, device):
    heads = {}
    block = report.get("block", 10)  # The original screen did not store a tap.
    for name in ("mamba", "reset"):
        saved = torch.load(run / f"{name}.pt", map_location="cpu", weights_only=True)
        if (saved["variant"], saved["backbone"], saved["seed"], saved["epoch"]) != (
                name, SHA256, report["seed"], report["epochs"]):
            raise ValueError(f"{name}.pt and results.json do not match")
        if saved.get("block", 10) != block:
            raise ValueError(f"{name}.pt and results.json disagree on ST-GCN block")
        head = TemporalAdapter(reset=name == "reset", block=block)
        head.load_state_dict(saved["adapter"], strict=True)
        heads[name] = head.to(device).eval()
    # Change only the recurrence flag. Keep the trained Mamba's local kernel,
    # current-step write/read, D, gate, normalization and residual projection.
    off = TemporalAdapter(reset=True, block=block)
    off.load_state_dict(heads["mamba"].state_dict(), strict=True)
    heads["history_off"] = off.to(device).eval()
    return heads


@torch.no_grad()
def predict(model, heads, dev, device):
    outputs = {k: [] for k in ("frozen", *heads)}
    for pooled, tokens, valid, _ in batches(dev, torch.arange(len(dev[-1])), device):
        outputs["frozen"].append(classify(model, pooled).cpu())
        for name, head in heads.items():
            outputs[name].append(classify(model, head(pooled, tokens, valid)).cpu())
    return {k: torch.cat(v).reshape(-1, len(CONDITIONS), 60) for k, v in outputs.items()}


def paired(full, other, labels):
    a, b = full.argmax(-1), other.argmax(-1)
    gain = ((a == labels) & (b != labels)).sum().item()
    loss = ((a != labels) & (b == labels)).sum().item()
    return dict(top1_changed=(a != b).sum().item(), mamba_only_correct=gain,
                other_only_correct=loss, delta_pp=100 * (gain - loss) / a.numel())


def summarize(outputs, labels, reference):
    # Clip-major ordering: clean, noise, joint block, frame block.
    y = labels.reshape(-1, len(CONDITIONS))
    if not (y == y[:, :1]).all():
        raise ValueError("Development views are not aligned")
    accuracy = {}
    for name, logits in outputs.items():
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite {name} scores")
        hits = (logits.argmax(-1) == y).double()
        accuracy[name] = dict(zip(CONDITIONS, (100 * hits.mean(0)).tolist()))
        accuracy[name]["mean_corrupted"] = 100 * hits[:, 1:].mean().item()
    for name in ("frozen", "reset", "mamba"):
        for key, value in accuracy[name].items():
            if abs(reference[name][key] - value) > 1e-6:
                raise ValueError(f"Replay mismatch {name}/{key}: {value} vs {reference[name][key]}")

    comparisons = {}
    for i, name in enumerate((*CONDITIONS, "all_corrupted")):
        cols = slice(1, None) if name == "all_corrupted" else i
        full = outputs["mamba"][:, cols]
        off = outputs["history_off"][:, cols]
        # Remove uniform class offsets, which cannot affect the decision.
        history = full - off
        correction = full - outputs["frozen"][:, cols]
        num = (history - history.mean(-1, keepdim=True)).norm().item()
        den = (correction - correction.mean(-1, keepdim=True)).norm().item()
        comparisons[name] = dict(
            n_views=y[:, cols].numel(),
            vs_history_off=paired(full, off, y[:, cols]),
            vs_reset=paired(full, outputs["reset"][:, cols], y[:, cols]),
            history_to_adapter_logit_norm=num / den if den else None)
    return dict(dev_pct=accuracy, paired=comparisons)


def diagnose(run, report, model, dev, device):
    """Reuse the development feature cache when called directly after training."""
    heads = load_heads(run, report, device)
    logits = predict(model, heads, dev, device)
    results = summarize(logits, dev[-1], report["summary"]["dev_pct"])
    results["block"] = report.get("block", 10)
    target = run / "history_diagnostic.json"
    target.write_text(json.dumps(results, indent=2))
    print("Replay OK. All three original development results reproduced.")
    print(json.dumps(results["paired"], indent=2))
    print(f"Saved {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "work_dir/mamba_probe/screen_2026")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    report = json.loads((args.run / "results.json").read_text())
    args.block = report.get("block", 10)
    if (report["weights"] != SHA256 or report["train_split_sha256"] != TRAIN_HASH or
            report["protocols"] != {k: PROTOCOLS[k] for k in CONDITIONS}):
        raise ValueError("Backbone, split or perturbation settings differ from the saved run")
    seed = report["seed"]
    _, samples = select_samples(args.raw, seed, smoke=report["epochs"] == 1)
    if report["dev"] != [path.stem for path, _ in samples]:
        raise ValueError("Development IDs or order differ from saved run")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = load_model(args.weights).to(args.device).requires_grad_(False)
    dev = encode(model, ProbeClips(samples, seed, False), args)
    diagnose(args.run, report, model, dev, args.device)


if __name__ == "__main__":
    main()
