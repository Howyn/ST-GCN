"""Choose a fixed input repair strength using only clean development accuracy."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from net.pose_refiner import PoseRefiner
from ntu60_eval import PROTOCOLS, RAW, ROOT, SHA256, WEIGHTS, Skeletons, load_model
from probe_data import CONDITIONS, TRAIN_HASH, select_samples
from probe_refiner import TRACKS, WINDOW, apply_correction, evaluate


STRENGTHS = (0.75, 0.50, 0.25)


def choose_alpha(correct, baseline, n):
    # Compare integer counts to avoid floating-point ambiguity at exactly 1 pp.
    return next((a for a in STRENGTHS if 100 * (baseline - correct[a]) <= n), None)


def load_run(args):
    report = json.loads((args.run / "results.json").read_text())
    args.seed = report["seed"]
    fit, dev = select_samples(args.raw, args.seed, smoke=report["epochs"] == 1)
    expected = dict(weights=SHA256, train_split_sha256=TRAIN_HASH, window=WINDOW,
                    tracks_per_clip=TRACKS, protocols={c: PROTOCOLS[c] for c in CONDITIONS},
                    fit=[[p.stem, CONDITIONS[i % len(CONDITIONS)]] for i, (p, _) in enumerate(fit)],
                    dev=[p.stem for p, _ in dev], labels=[label for _, label in dev])
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f"Run manifest mismatch: {key}")
    nets = {"frozen": None}
    for name in ("reset", "mamba"):
        saved = torch.load(args.run / f"{name}.pt", map_location="cpu", weights_only=True)
        if (saved["variant"], saved["seed"], saved["epochs"]) != (name, args.seed, report["epochs"]):
            raise ValueError(f"Wrong checkpoint: {name}.pt")
        net = PoseRefiner(reset=name == "reset")
        net.load_state_dict(saved["refiner"], strict=True)
        nets[name] = net.to(args.device).eval()
    return report, dev, nets


@torch.no_grad()
def select_on_clean(model, nets, dev, args, report):
    # Never expose the selection step to the corrupted development views.
    loader = DataLoader(Skeletons(dev, ["clean"], args.seed), batch_size=16,
                        num_workers=args.workers)
    predictions = {k: [] for k in (*nets, *STRENGTHS)}
    for i, (batch, _) in enumerate(loader):
        x = batch["clean"].to(args.device)
        repaired = nets["mamba"].refine(x)
        inputs = {"frozen": x, "reset": nets["reset"].refine(x), "mamba": repaired}
        inputs.update({a: apply_correction(x, repaired, a) for a in STRENGTHS})
        for name, view in inputs.items():
            logits = model(view)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite clean logits: {name}")
            predictions[name].extend(logits.argmax(1).cpu().tolist())
        if (i + 1) % 25 == 0 or i + 1 == len(loader):
            print(f"Clean {len(predictions['frozen'])}/{len(dev)}", flush=True)
    for key in nets:
        if predictions[key] != [row[0] for row in report["predictions"][key]]:
            raise ValueError(f"Clean replay mismatch: {key}. Check the run directory and environment.")
    correct = {k: sum(a == b for a, b in zip(pred, report["labels"]))
               for k, pred in predictions.items()}
    return choose_alpha(correct, correct["frozen"], len(dev)), correct


def passes_screen(predictions, labels):
    targets = torch.tensor(labels)[:, None]
    hits = {k: torch.tensor(pred) == targets for k, pred in predictions.items()}
    clean = {k: int(v[:, 0].sum()) for k, v in hits.items()}
    noisy = {k: int(v[:, 1:].sum()) for k, v in hits.items()}
    n = len(labels)
    return (100 * (clean["frozen"] - clean["mamba"]) <= n
            and noisy["mamba"] > noisy["frozen"]
            and 200 * (noisy["mamba"] - noisy["reset"]) >= n * (len(CONDITIONS) - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "work_dir/refiner_probe/screen_2026")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    report, dev, nets = load_run(args)
    model = load_model(args.weights).to(args.device).requires_grad_(False)
    alpha, correct = select_on_clean(model, nets, dev, args, report)
    print("Clean replay OK. Counts:", correct, "selected_alpha:", alpha, flush=True)
    result = dict(seed=args.seed, n=len(dev), selected_alpha=alpha, clean_correct=correct,
                  clean_pct={k: 100 * v / len(dev) for k, v in correct.items()},
                  passed=False, dev=report["dev"], labels=report["labels"],
                  weights=SHA256, protocols=report["protocols"])
    if alpha is not None:
        summary, predictions = evaluate(model, nets, dev, args, alpha=alpha)
        if predictions["frozen"] != report["predictions"]["frozen"]:
            raise ValueError("Frozen ST-GCN predictions differ from the original screen")
        clean_hits = sum(row[0] == y for row, y in zip(predictions["mamba"], report["labels"]))
        if clean_hits != correct[alpha]:
            raise ValueError("Selected clean accuracy changed between evaluation passes")
        result.update(summary=summary, predictions=predictions,
                      passed=passes_screen(predictions, report["labels"]))
        print(json.dumps(summary, indent=2))
    else:
        print("No strength passed the clean constraint. Skipped corrupted views.")
    target = args.run / "calibration.json"
    target.write_text(json.dumps(result, indent=2))
    print(f"passed={result['passed']} saved={target}")


if __name__ == "__main__":
    main()
