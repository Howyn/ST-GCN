"""Diagnose existing causal NTU60 checkpoints using only their fit and dev samples."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from net.online_st_gcn import OnlineSTGCN
from ntu60_eval import RAW, ROOT, TRAIN
from online_ntu60 import CONDITIONS, DEV_SUBJECTS, Clips, collate, loader, read_json, seed_for, write_json


POINTS = ("frame_32", "full")
CONTROLS = ("slot_only", "zero")


def select(rows, raw, per_class, seed, *, dev):
    groups = defaultdict(list)
    for name, label in rows:
        # Check the saved manifest stays on the official training-subject side.
        if not name.isalnum() or len(name) != 20 or not name[9:12].isdigit():
            raise ValueError(f"Invalid NTU60 sample ID: {name}")
        subject = int(name[9:12])
        if subject not in TRAIN or (subject in DEV_SUBJECTS) != dev:
            raise ValueError(f"Unexpected subject for the saved split: {name}")
        groups[label].append((raw / f"{name}.skeleton", label))
    return sorted(sample for items in groups.values()
                  for sample in sorted(items, key=lambda row: seed_for(seed, row[0].stem))[:per_class])


def control_inputs(clean):
    # Keep only the presence of each person slot at each timestamp.
    present = clean.ne(0).any(dim=(1, 3), keepdim=True)
    # A non-degenerate fixed set of joints survives the centered representation.
    joint = torch.linspace(-1, 1, clean.size(3), device=clean.device, dtype=clean.dtype)
    dummy_xyz = torch.stack((0.25 + joint * 0.2, 0.5 + joint.square() * 0.3,
                             2.5 + joint * 0.1)).view(1, 3, 1, -1, 1)
    slot_only = (present * dummy_xyz).expand_as(clean).contiguous()
    return slot_only, torch.zeros_like(clean)


def mean_or_none(values):
    return float(np.mean(values)) if values else None


@torch.inference_mode()
def audit(model, samples, args, seed, conditions):
    dataset = Clips(samples, conditions, seed)
    stats = defaultdict(lambda: defaultdict(list))
    for batches, labels, lengths in loader(dataset, args):
        labels = labels.to(args.device)
        lengths = lengths.to(args.device)
        clean = batches[0].to(args.device)
        inputs = [clean] + [x.to(args.device) for x in batches[1:]] + list(control_inputs(clean))
        rows = torch.arange(len(labels), device=clean.device)
        clean_scores = {}
        for condition, x in zip((*conditions, *CONTROLS), inputs):
            logits = model(x)
            for point, endpoint in (("frame_32", torch.full_like(lengths, 32)), ("full", lengths)):
                valid = lengths >= endpoint
                index = torch.minimum(endpoint, lengths) - 1
                score = logits[rows, index]
                pred = score.argmax(-1)
                if condition == "clean":
                    clean_scores[point] = score, pred
                ref, ref_pred = clean_scores[point]
                window = torch.arange(x.size(2), device=x.device)[None, :] < endpoint[:, None]
                changed = x.ne(clean).any(dim=(1, 3, 4)) & window
                delta = score - ref
                logit_change = (delta - delta.mean(dim=-1, keepdim=True)).abs().amax(dim=-1)
                item = stats[point, condition]
                item["pred"].extend(pred[valid].tolist())
                item["correct"].extend(pred[valid].eq(labels[valid]).tolist())
                item["argmax_changed"].extend(pred[valid].ne(ref_pred[valid]).tolist())
                item["input_changed"].extend(changed.any(dim=-1)[valid].tolist())
                item["centered_logit_max_delta"].extend(logit_change[valid].tolist())
    report = {point: {} for point in POINTS}
    for (point, condition), item in stats.items():
        counts = Counter(item["pred"])
        report[point][condition] = dict(total=len(item["pred"]), top1=mean_or_none(item["correct"]),
                                        classes=len(counts), most_common=counts.most_common(3),
                                        argmax_changed=sum(item["argmax_changed"]),
                                        input_changed=sum(item["input_changed"]),
                                        mean_centered_logit_max_delta=mean_or_none(item["centered_logit_max_delta"]))
    return report


def overfit(samples, args, seed, coordinates):
    """Fit four clean classes, using the full endpoint and a fixed in-memory batch."""
    groups_by_label = defaultdict(list)
    for sample in samples:
        groups_by_label[sample[1]].append(sample)
    classes = sorted({label for _, label in samples}, key=lambda label: seed_for(seed, "class", label))[:4]
    chosen = [sample for label in classes for sample in groups_by_label[label][:2]]
    if len(classes) < 4 or len(chosen) < 8:
        raise ValueError("The overfit probe requires four classes with two clips each")
    dataset = Clips(chosen, ("clean",), seed)
    (batch,), labels, lengths = collate([dataset[i] for i in range(len(dataset))])
    batch, labels, lengths = (tensor.to(args.device) for tensor in (batch, labels, lengths))
    torch.manual_seed(seed)
    model = OnlineSTGCN("conv", dropout=0, coordinates=coordinates).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    groups = torch.arange(len(labels), device=batch.device).split(args.batch)

    def final_scores(indices):
        rows = torch.arange(len(indices), device=batch.device)
        return model(batch[indices])[rows, lengths[indices] - 1]

    trace = []
    for step in range(args.overfit_steps + 1):
        if step % 20 == 0 or step == args.overfit_steps:
            with torch.no_grad():
                scores = torch.cat([final_scores(ix) for ix in groups])
                correct = scores.argmax(-1).eq(labels).sum().item()
                trace.append(dict(step=step, correct=correct, total=len(labels),
                                  loss=F.cross_entropy(scores, labels).item()))
                if correct == len(labels) or step == args.overfit_steps:
                    break
        optimizer.zero_grad(set_to_none=True)
        for ix in groups:
            loss = F.cross_entropy(final_scores(ix), labels[ix], reduction="sum") / len(labels)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return dict(ids=[path.stem for path, _ in chosen], labels=[label for _, label in chosen], trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "work_dir/online_stgcn_mamba/dev_2026")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-class", type=int, default=4)
    parser.add_argument("--overfit-steps", type=int, default=160, help="0 skips the clean FP32 probe")
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 0 or args.per_class < 2 or args.overfit_steps < 0:
        parser.error("Use a positive batch, at least two clips per class and nonnegative workers/steps")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    manifest_path = args.run / "protocol.json"
    if not manifest_path.is_file():
        parser.error(f"Missing {manifest_path}. Complete development training first.")
    manifest = read_json(manifest_path)
    protocol = manifest["protocol"]
    missing = [f"{variant}.pt" for variant in protocol["variants"]
               if not (args.run / f"{variant}.pt").is_file()]
    if missing:
        parser.error(f"Missing checkpoint(s) in {args.run}: {', '.join(missing)}. "
                     "Complete development training before running diagnostics.")
    seed = protocol["seed"]
    coordinates = protocol.get("coordinates", "legacy")
    fit = select(manifest["train"], args.raw, args.per_class, seed, dev=False)
    dev = select(manifest["dev"], args.raw, args.per_class, seed, dev=True)
    report = dict(checkpoint_commit=protocol["commit"], coordinates=coordinates,
                  seed=seed, per_class=args.per_class,
                  sample_ids={"fit": [path.stem for path, _ in fit], "dev": [path.stem for path, _ in dev]},
                  audit={})
    for variant in protocol["variants"]:
        model = OnlineSTGCN(variant, coordinates=coordinates)
        model.load_state_dict(torch.load(args.run / f"{variant}.pt", map_location="cpu", weights_only=True))
        model.to(args.device).eval()
        report["audit"][variant] = {}
        for split, samples in (("fit", fit), ("dev", dev)):
            metrics = audit(model, samples, args, seed, CONDITIONS)
            report["audit"][variant][split] = metrics
            print(variant, split, flush=True)
            for point, conditions in metrics.items():
                for condition, stats in conditions.items():
                    print(f"  {point} {condition} {stats}", flush=True)
        del model
    if args.overfit_steps:
        report["overfit"] = overfit(fit, args, seed, coordinates)
        print("clean FP32 overfit", report["overfit"]["trace"], flush=True)
    path = args.run / "diagnostic.json"
    write_json(path, report)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
