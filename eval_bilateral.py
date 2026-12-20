"""Evaluate the locked bilateral filter and Mamba + bilateral on NTU60 X-Sub."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from calibrate_refiner import load_run
from eval_refiner import check_calibration, evaluate_split, summarize as refiner_summary
from net.temporal_bilateral import bilateral_tracks
from ntu60_eval import RAW, ROOT, SHA256, TEST_IDS_SHA256, WEIGHTS, load_model, test_split
from probe_data import CONDITIONS, ProbeClips
from probe_sg import BILATERAL_SPEC, predict_filtered, summarize


VARIANTS = ("frozen", "a", "b", "ab")


def validate_rows(rows, n, name):
    a = np.asarray(rows)
    if (a.shape != (n, len(CONDITIONS)) or a.dtype.kind not in "iu"
            or np.any((a < 0) | (a >= 60))):
        raise ValueError(f"Invalid predictions for {name}")


def check_screen(report, calibration, screen):
    alpha = check_calibration(report, calibration)
    expected = dict(seed=report["seed"], ids=report["dev"], labels=report["labels"],
                    weights=SHA256, protocols=report["protocols"], conditions=list(CONDITIONS),
                    filter=BILATERAL_SPEC, alpha=alpha)
    for key, value in expected.items():
        if screen[key] != value:
            raise ValueError(f"Bilateral development mismatch: {key}")
    pred = screen["predictions"]
    for key in VARIANTS:
        validate_rows(pred[key], 1200, key)
    if (pred["a"] != calibration["predictions"]["mamba"]
            or pred["frozen"] != calibration["predictions"]["frozen"]):
        raise ValueError("Development predictions differ from calibration")
    replay = summarize(pred, report["labels"])
    if not replay["passed"] or any(screen["summary"][k] != v for k, v in replay.items()):
        raise ValueError("Expected a passing, reproducible bilateral development screen")
    return alpha


def cached_predictions(data, samples, settings):
    for key, value in settings.items():
        if data["manifest"][key] != value:
            raise ValueError(f"Module A test manifest mismatch: {key}")
    if (data["done"] != len(samples) or data["ids"] != [p.stem for p, _ in samples]
            or data["labels"] != [y for _, y in samples]):
        raise ValueError("Module A test IDs, labels or length differ")
    preds = data["predictions"]
    for key in ("frozen", "mamba", "reset"):
        validate_rows(preds[key], len(samples), key)
    if any(data["summary"][k] != v for k, v in refiner_summary(preds, data["labels"]).items()):
        raise ValueError("Module A test summary does not match saved predictions")
    return {"frozen": torch.tensor(preds["frozen"]), "a": torch.tensor(preds["mamba"])}


def test_summary(predictions, labels):
    result = summarize(predictions, labels)
    result["top1_pct"] = result.pop("dev_pct")
    for scores in result["top1_pct"].values():
        scores["mean_drop_pp"] = scores["clean"] - scores["mean_corrupted"]
    hits = {key: np.asarray(pred) == np.asarray(labels)[:, None] for key, pred in predictions.items()}
    result["paired"] = {}
    for other in ("frozen", "a", "b"):
        gain = (hits["ab"] & ~hits[other]).sum(0)
        loss = (hits[other] & ~hits["ab"]).sum(0)
        result["paired"][other] = {c: dict(ab_only=int(g), other_only=int(l))
                                   for c, g, l in zip(CONDITIONS, gain, loss)}
    return result


def run_test(model, refiner, samples, cached, args, manifest):
    def predict(batch, pos):
        rows = None if cached is None else {k: v[pos:pos + len(batch)] for k, v in cached.items()}
        return predict_filtered(model, refiner, batch, manifest["alpha"], bilateral_tracks, cached=rows)

    return evaluate_split(args, samples, manifest, "bilateral_xsub", VARIANTS, predict, test_summary)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "work_dir/refiner_probe/screen_2026")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--recompute", action="store_true", help="Classify all four variants without cache")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    report, dev, nets = load_run(args)
    calibration = json.loads((args.run / "calibration.json").read_text())
    screen_bytes = (args.run / "bilateral_dev.json").read_bytes()
    screen = json.loads(screen_bytes)
    alpha = check_screen(report, calibration, screen)
    model = load_model(args.weights).to(args.device).requires_grad_(False)
    batch, _ = next(iter(DataLoader(ProbeClips(dev[:4], args.seed, False), batch_size=4)))
    for key, pred, _ in predict_filtered(model, nets["mamba"], batch.to(args.device), alpha, bilateral_tracks):
        if pred.tolist() != screen["predictions"][key][:4]:
            raise ValueError(f"Development replay mismatch for {key}")
    print(f"Four-way dev replay OK. Locked alpha={alpha}, seed={args.seed}, {BILATERAL_SPEC}")
    samples = test_split(args.raw)
    hashes = {name: hashlib.sha256((args.run / f"{name}.pt").read_bytes()).hexdigest()
              for name in ("mamba", "reset")}
    settings = dict(seed=args.seed, alpha=alpha, stgcn=SHA256, refiners=hashes,
                    split=TEST_IDS_SHA256, protocols=report["protocols"], conditions=list(CONDITIONS),
                    torch=str(torch.__version__), numpy=np.__version__, device=args.device)
    previous = args.run / "xsub_test.json"
    cached = digest = None
    if previous.exists() and not args.recompute:
        raw = previous.read_bytes()
        cached = cached_predictions(json.loads(raw), samples, settings)
        digest = hashlib.sha256(raw).hexdigest()
        print("Verified and reusing frozen and A test predictions.")
    else:
        print("Classifying all four variants.")
    manifest = dict(settings, filter=BILATERAL_SPEC, previous_sha256=digest,
                    screen_sha256=hashlib.sha256(screen_bytes).hexdigest())
    result = run_test(model, nets["mamba"], samples, cached, args, manifest)
    print(json.dumps(result["summary"], indent=2))
    subset = result["excluding_pilot"]
    print("Excluding pilot clips:", subset["n"], json.dumps(subset["ab_minus_pp"], indent=2))


if __name__ == "__main__":
    main()
