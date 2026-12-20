"""Screen one temporal filter with and without the calibrated Mamba refiner."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from calibrate_refiner import load_run
from eval_refiner import check_calibration, write_json
from net.sg_filter import smooth_tracks
from net.temporal_bilateral import RANGE_MULTIPLIER, TIME_SIGMA, bilateral_tracks
from ntu60_eval import RAW, ROOT, WEIGHTS, load_model
from probe_data import CONDITIONS, ProbeClips
from probe_refiner import apply_correction


BILATERAL_SPEC = dict(name="temporal_bilateral", window=5, time_sigma_frames=TIME_SIGMA,
                      range_multiplier=RANGE_MULTIPLIER, scale="per_slot_median_abs_second_difference",
                      valid_windows_only=True, position="after_repair")


def summarize(predictions, labels):
    y = torch.as_tensor(labels)[:, None]
    hits = {k: torch.as_tensor(v).eq(y) for k, v in predictions.items()}
    scores = {}
    for k, h in hits.items():
        pct = h.double().mean(0) * 100
        scores[k] = dict(zip(CONDITIONS, pct.tolist()), mean_corrupted=pct[1:].mean().item())

    comparisons = {}
    for name in ("frozen", "a", "b"):
        diff = hits["ab"].long() - hits[name].long()
        change = diff.double().mean(0) * 100
        comparisons[name] = dict(zip(CONDITIONS, change.tolist()),
                                 mean_corrupted=change[1:].mean().item())

    # Use counts for inclusive thresholds on either split.
    n = len(labels)
    clean, noise, joint = (CONDITIONS.index(k) for k in ("clean", "gaussian", "joint_block20"))

    def gain(key, col):
        return int(hits["ab"][:, col].sum() - hits[key][:, col].sum())

    checks = dict(
        clean_loss_vs_frozen_le_1pp=gain("frozen", clean) * 100 >= -n,
        gaussian_gain_vs_a=gain("a", noise) > 0,
        joint_loss_vs_a_le_1pp=gain("a", joint) * 100 >= -n,
        mean_gain_vs_a_ge_half_pp=gain("a", slice(1, None)) * 200 >= n * 3,
        mean_gain_vs_b_ge_half_pp=gain("b", slice(1, None)) * 200 >= n * 3,
    )
    return dict(n=n, dev_pct=scores, ab_minus_pp=comparisons, checks=checks, passed=all(checks.values()))


def predict_filtered(model, refiner, inputs, alpha, filter_fn, cached=None, move_sums=None):
    """Common forward pass for screening and testing. Cached rows replace classification only."""
    x = inputs.flatten(0, 1)
    a = apply_correction(x, refiner.refine(x), alpha)
    variants = {"frozen": x, "a": a, "b": filter_fn(x), "ab": filter_fn(a)}
    # Only the metrics below can see the corresponding clean reference.
    reference = inputs[:, :1].expand_as(inputs).flatten(0, 1)
    support = x.ne(0).any(1) & reference.ne(0).any(1)
    counts = support.flatten(1).sum(1).clamp_min(1)

    def distance(left, right):
        dist = (left - right).norm(dim=1)
        err = (dist * support).flatten(1).sum(1) / counts
        return err.view(len(inputs), -1)

    if move_sums is not None:
        for name, source in (("b", x), ("ab", a)):
            move_sums[name] += distance(variants[name], source).double().sum(0).cpu() * 1000
    for name, view in variants.items():
        if cached is not None and name in ("frozen", "a"):
            pred = cached[name]
        else:
            logits = model(view)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite {name} logits")
            pred = logits.argmax(1).view(len(inputs), -1).cpu()
        yield name, pred, distance(view, reference).cpu()


@torch.no_grad()
def screen(model, refiner, dev, args, calibration, alpha, filter_fn=smooth_tracks):
    loader = DataLoader(ProbeClips(dev, args.seed, False), batch_size=4, num_workers=args.workers)
    preds = {key: [] for key in ("frozen", "a", "b", "ab")}
    error_sums = {key: torch.zeros(len(CONDITIONS), dtype=torch.float64) for key in preds}
    move_sums = {key: torch.zeros_like(error_sums[key]) for key in ("b", "ab")}
    for step, (batch, labels) in enumerate(loader):
        start = len(preds["frozen"])
        if labels.tolist() != calibration["labels"][start:start + len(labels)]:
            raise ValueError(f"Calibration labels mismatch at batch {step}")
        inputs = batch.to(args.device)
        for name, prediction, err in predict_filtered(model, refiner, inputs, alpha, filter_fn,
                                                      move_sums=move_sums):
            pred = prediction.tolist()
            if name in ("frozen", "a"):
                previous = calibration["predictions"]["mamba" if name == "a" else "frozen"]
                if pred != previous[start:start + len(labels)]:
                    raise ValueError(f"Calibration replay mismatch: {name}, batch {step}")
            preds[name].extend(pred)
            error_sums[name] += err.double().sum(0) * 1000
        if (step + 1) % 50 == 0 or step + 1 == len(loader):
            print(f"Dev {len(preds['ab'])}/{len(dev)}", flush=True)

    summary = summarize(preds, calibration["labels"])
    for metric, sums in (("mean_joint_error_mm", error_sums), ("filter_displacement_mm", move_sums)):
        summary[metric] = {k: dict(zip(CONDITIONS, (v / len(dev)).tolist())) for k, v in sums.items()}
    return summary, preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "work_dir/refiner_probe/screen_2026")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--filter", choices=("sg5", "bilateral"), default="sg5")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    report, dev, nets = load_run(args)
    calibration = json.loads((args.run / "calibration.json").read_text())
    alpha = check_calibration(report, calibration)
    model = load_model(args.weights).to(args.device).requires_grad_(False)
    filter_fn, spec = smooth_tracks, "SG(5,2) after repair, valid windows only"
    if args.filter == "bilateral":
        filter_fn, spec = bilateral_tracks, BILATERAL_SPEC
    print(f"Development only, n={len(dev)}, seed={args.seed}, alpha={alpha}, filter={spec}")
    summary, preds = screen(model, nets["mamba"], dev, args, calibration, alpha, filter_fn)
    output = args.run / f"{args.filter}_dev.json"
    result = dict(seed=args.seed, alpha=alpha, filter=spec,
                  protocols=report["protocols"], conditions=list(CONDITIONS), weights=report["weights"],
                  ids=report["dev"], labels=report["labels"], summary=summary, predictions=preds)
    write_json(output, result)
    print("Frozen and A replay OK.")
    print(json.dumps(summary, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
