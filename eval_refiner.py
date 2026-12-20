"""Locked NTU60 X-Sub evaluation of saved Mamba and Reset trajectory refiners."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from calibrate_refiner import load_run, passes_screen
from ntu60_eval import (PROTOCOLS, RAW, ROOT, SHA256, TEST_IDS_SHA256, WEIGHTS,
                        load_model, test_split)
from probe_data import CONDITIONS, ProbeClips
from probe_refiner import predict_views


def check_calibration(report, calibration):
    for key in ("seed", "dev", "labels", "weights", "protocols"):
        if report[key] != calibration[key]:
            raise ValueError(f"Calibration manifest mismatch: {key}")
    if (report["epochs"] != 6 or report["seed"] != 2026 or calibration["n"] != 1200
            or calibration["selected_alpha"] != 0.5 or not calibration["passed"]
            or not passes_screen(calibration["predictions"], report["labels"])):
        raise ValueError("Expected the passed six-epoch screen with seed 2026 and alpha=0.5")
    return calibration["selected_alpha"]


def baseline_predictions(folder, samples, seed):
    """Reuse both original runs only if every clip, label and protocol matches."""
    parts = [CONDITIONS[:2], CONDITIONS[2:]]
    files = [folder / f"{'_'.join(part)}_{len(samples)}_seed{seed}.json" for part in parts]
    if not all(path.is_file() for path in files):
        print("Baseline files missing. Evaluating the frozen ST-GCN in this run.")
        return None
    labels = [y for _, y in samples]
    columns = []
    for path, part in zip(files, parts):
        data = json.loads(path.read_text())
        expected = dict(seed=seed, n=len(samples), sha256=SHA256, split_sha256=TEST_IDS_SHA256,
                        ids=[p.stem for p, _ in samples], labels=labels,
                        protocols={k: PROTOCOLS[k] for k in part})
        for key, value in expected.items():
            if data[key] != value:
                raise ValueError(f"Baseline mismatch for {key} in {path}. Use --recompute-frozen.")
        for key in part:
            pred = data["predictions"][key]
            if len(pred) != len(labels) or not all(type(p) is int and 0 <= p < 60 for p in pred):
                raise ValueError(f"Invalid predictions in {path}")
            acc = 100 * sum(a == b for a, b in zip(pred, labels)) / len(labels)
            if abs(acc - data["top1_pct"][key]) > 1e-6:
                raise ValueError(f"Baseline accuracy mismatch for {key} in {path}")
            columns.append(pred)
    print("Baseline IDs, labels, protocols, seed, weights and prediction counts verified.")
    return torch.tensor(columns).T.contiguous()


def summarize(predictions, labels):
    hits = {k: np.asarray(pred) == np.asarray(labels)[:, None] for k, pred in predictions.items()}
    accuracy, deltas, pairs = {}, {}, {}
    for name, correct in hits.items():
        pct = 100 * correct.mean(0)
        accuracy[name] = dict(zip(CONDITIONS, pct.tolist()),
                              mean_corrupted=float(pct[1:].mean()),
                              mean_drop_pp=float(pct[0] - pct[1:].mean()))
    for key in ("frozen", "reset"):
        gain = (hits["mamba"] & ~hits[key]).sum(0)
        loss = (hits[key] & ~hits["mamba"]).sum(0)
        diff = 100 * (gain - loss) / len(labels)
        deltas[key] = dict(zip(CONDITIONS, diff.tolist()), mean_corrupted=float(diff[1:].mean()))
        pairs[key] = {c: dict(mamba_only=int(g), other_only=int(l))
                      for c, g, l in zip(CONDITIONS, gain, loss)}
    return dict(n=len(labels), top1_pct=accuracy, mamba_minus_pp=deltas, paired=pairs)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def run_test(model, nets, samples, cached, args, manifest):
    def predict(batch, pos):
        saved = cached[pos:pos + len(batch)] if cached is not None else None
        return predict_views(model, nets, batch, manifest["alpha"], cached_frozen=saved)

    return evaluate_split(args, samples, manifest, "xsub_test", tuple(nets), predict, summarize)


@torch.no_grad()
def evaluate_split(args, samples, manifest, stem, variants, predict, summarize_fn):
    """Run paired views in fixed order with separate resumable files for each experiment."""
    target = args.run / f"{stem}.json"
    progress = args.run / f"{stem}.partial.json"
    state = dict(manifest=manifest, done=0, predictions={k: [] for k in variants},
                 errors_m={k: [] for k in variants})
    for file in (target, progress):
        if file.exists():
            state = json.loads(file.read_text())
            if state["manifest"] != manifest:
                raise ValueError(f"Run settings changed. Keep the previous results separate: {file}")
            break
    start = state["done"]
    if not 0 <= start <= len(samples) or any(
            len(state[field][key]) != start for field in ("predictions", "errors_m") for key in variants):
        raise ValueError(f"Inconsistent progress for {stem}")
    if target.exists():
        if (start != len(samples) or state["ids"] != [p.stem for p, _ in samples]
                or state["labels"] != [y for _, y in samples]):
            raise ValueError(f"Inconsistent completed result in {target}")
        print(f"Already completed: {target}")
        return state
    if start:
        print(f"Resuming {start}/{len(samples)}")
    loader = DataLoader(ProbeClips(samples[start:], args.seed, False), batch_size=4,
                        num_workers=args.workers, pin_memory=args.device == "cuda")
    for batch, _ in loader:
        pos = state["done"]
        for key, pred, err in predict(batch.to(args.device, non_blocking=True), pos):
            state["predictions"][key].extend(pred.tolist())
            state["errors_m"][key].extend(err.tolist())
        state["done"] += len(batch)
        if state["done"] % 400 == 0 or state["done"] == len(samples):
            write_json(progress, state)
            print(f"X-Sub {state['done']}/{len(samples)}", flush=True)
    labels = [y for _, y in samples]
    preds = state["predictions"]
    state.update(ids=[p.stem for p, _ in samples], labels=labels, summary=summarize_fn(preds, labels))
    state["summary"]["mean_joint_error_mm"] = {
        k: dict(zip(CONDITIONS, (1000 * np.mean(v, axis=0)).tolist()))
        for k, v in state["errors_m"].items()}
    # The exploratory 600 clips were drawn by ntu60_eval.py with seed 2026.
    keep = np.random.default_rng(2026).permutation(len(samples))[600:]
    if keep.size:
        state["excluding_pilot"] = summarize_fn({k: np.asarray(v)[keep] for k, v in preds.items()},
                                                np.asarray(labels)[keep])
    write_json(target, state)
    print(f"Saved {target}")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "work_dir/refiner_probe/screen_2026")
    parser.add_argument("--baseline", type=Path, default=ROOT / "work_dir/ntu60_xsub")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--recompute-frozen", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    report, dev, nets = load_run(args)
    calibration = json.loads((args.run / "calibration.json").read_text())
    alpha = check_calibration(report, calibration)
    samples = test_split(args.raw)
    cached = None if args.recompute_frozen else baseline_predictions(args.baseline, samples, args.seed)
    model = load_model(args.weights).to(args.device).requires_grad_(False)
    check, _ = next(iter(DataLoader(ProbeClips(dev[:4], args.seed, False), batch_size=4)))
    for name, pred, _ in predict_views(model, nets, check.to(args.device), alpha):
        if pred.tolist() != calibration["predictions"][name][:4]:
            raise ValueError(f"Development replay mismatch: {name}")
    hashes = {name: hashlib.sha256((args.run / f"{name}.pt").read_bytes()).hexdigest()
              for name in ("mamba", "reset")}
    manifest = dict(seed=args.seed, alpha=alpha, stgcn=SHA256, refiners=hashes,
                    split=TEST_IDS_SHA256, protocols=report["protocols"], conditions=list(CONDITIONS),
                    torch=str(torch.__version__), numpy=np.__version__, device=args.device,
                    baseline_cache=None if cached is None else hashlib.sha256(cached.numpy().tobytes()).hexdigest())
    print(f"Dev batch replay OK. Locked alpha={alpha} seed={args.seed} n={len(samples)}")
    result = run_test(model, nets, samples, cached, args, manifest)
    print(json.dumps(result["summary"], indent=2))
    print("Excluding pilot clips:", result["excluding_pilot"]["n"],
          json.dumps(result["excluding_pilot"]["mamba_minus_pp"], indent=2))


if __name__ == "__main__":
    main()
