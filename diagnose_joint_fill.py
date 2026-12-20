"""Development-only diagnostics for joint filling with the original frozen models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from calibrate_refiner import load_run
from eval_bilateral import check_screen
from eval_refiner import write_json
from ntu60_eval import (PROTOCOLS, RAW, ROOT, SHA256, WEIGHTS, fill_visible_mean,
                        load_model, perturb, perturb_spec, read_xyz)
from probe_data import CONDITIONS
from probe_sg import BILATERAL_SPEC
from supplement_views import Inference


SIGMA_MM = (0, 2, 5, 10)
PERTURBATION = "joint_block20"
VIEWS = ("zero", "observable_zero_to_mean", *(f"mean_{s}mm" for s in SIGMA_MM))
AUDIT = ("masked_joints", "identified_masked_joints", "filled_preexisting_zeros",
         "jittered_masked_joints", "normalized_equals_standard_clips")


def normalize_local_zeros(zero):
    valid = np.any(zero != 0, axis=0)
    local_zero = ~valid & valid.any(axis=1, keepdims=True)
    return fill_visible_mean(zero, valid, local_zero), local_zero


def diagnostic_views(clean, name, seed):
    # Existing sampler ensures exactly the same joints, counts and runs as the main protocol.
    zero = perturb_spec(clean, name, dict(PROTOCOLS[PERTURBATION], fill="zero"), seed)
    mean = perturb(clean, name, PERTURBATION, seed)
    normalized, identified = normalize_local_zeros(zero)

    # Clean reference and true mask are used for corruption generation and audit only.
    masked = clean.any(axis=0) & ~zero.any(axis=0)
    eligible = masked & zero.any(axis=(0, 2))[:, None, :]
    key = f"{seed}/{name}/joint-fill-jitter".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    directions = rng.standard_normal((3, int(eligible.sum()))).astype(np.float32)

    data = np.zeros((len(VIEWS), 3, 300, 25, 2), dtype=np.float32)
    data[:3, :, :clean.shape[1]] = np.stack((zero, normalized, mean))
    for i, sigma in enumerate(SIGMA_MM[1:], 3):
        offset = mean.copy()
        offset[:, eligible] += (sigma / 1000) * directions
        data[i, :, :clean.shape[1]] = offset
    audit = [masked.sum(), (masked & identified).sum(), (identified & ~masked).sum(),
             eligible.sum(), np.array_equal(normalized, mean)]
    return data, np.array(audit, dtype=np.int64)


class JointViews(Dataset):
    def __init__(self, samples, seed):
        self.samples = samples
        self.seed = seed

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, _ = self.samples[index]
        return diagnostic_views(read_xyz(path), path.stem, self.seed)


def paired(left, right, labels):
    left_correct = np.asarray(left) == labels
    right_correct = np.asarray(right) == labels
    gain = int((left_correct & ~right_correct).sum())
    loss = int((right_correct & ~left_correct).sum())
    return dict(left_only_correct=gain, right_only_correct=loss, delta_pp=100*(gain-loss)/len(labels))


def summarize(rows, labels):
    accuracy = {v: {m: 100*int((np.asarray(p) == labels).sum())/len(labels)
                    for m, p in variants.items()}
                for v, variants in rows.items()}
    d1 = {}
    for view in VIEWS[:2]:
        variants = rows[view]
        d1[view] = dict(top1_pct=accuracy[view], a_minus_frozen=paired(variants["a"], variants["frozen"], labels))
    d1["observable_zero_to_mean"]["ab_minus_frozen"] = paired(
        rows[VIEWS[1]]["ab"], rows[VIEWS[1]]["frozen"], labels)
    d1["normalization_only"] = paired(rows[VIEWS[1]]["frozen"], rows[VIEWS[0]]["frozen"], labels)
    d2 = []
    reference = None
    for sigma, view in zip(SIGMA_MM, VIEWS[2:]):
        variants = rows[view]
        comparison = paired(variants["a"], variants["frozen"], labels)
        if sigma == 0:
            reference = comparison["delta_pp"]
        d2.append(dict(sigma_mm=sigma, top1_pct=accuracy[view], a_minus_frozen=comparison,
                       a_gain_change_vs_0mm_pp=comparison["delta_pp"]-reference))
    return dict(zero_representation=d1, jitter_sensitivity=d2)


@torch.no_grad()
def evaluate(engine, dev, seed):
    args = engine.args
    loader = DataLoader(JointViews(dev, seed), batch_size=4, num_workers=args.workers,
                        pin_memory=args.device == "cuda")
    rows = {v: {"frozen": [], "a": []} for v in VIEWS}
    rows[VIEWS[1]]["ab"] = []
    totals = np.zeros(len(AUDIT), dtype=np.int64)
    done = 0
    for batch, audit in loader:
        for start, stop, models in ((0, 1, ("frozen", "a")), (1, 2, ("frozen", "a", "ab")),
                                    (2, len(VIEWS), ("frozen", "a"))):
            group = batch[:, start:stop].flatten(0, 1).to(args.device)
            for method, pred in engine.forward(group, models, {}).items():
                for i, column in enumerate(pred.reshape(len(batch), stop-start).T):
                    rows[VIEWS[start+i]][method].extend(column.tolist())
        totals += audit.sum(0).numpy()
        done += len(batch)
        if done % 200 == 0 or done == len(dev):
            print(f"Development {done}/{len(dev)}", flush=True)
    return rows, dict(zip(AUDIT, totals.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026")
    parser.add_argument("--output", type=Path, default=ROOT/"work_dir/joint_fill_diagnostics_2026/dev.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Use --output for a separate run.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    report, dev, nets = load_run(args)
    screen_path = args.run/"bilateral_dev.json"
    screen = json.loads(screen_path.read_bytes())
    alpha = check_screen(report, json.loads((args.run/"calibration.json").read_bytes()), screen)
    model = load_model(args.weights).to(args.device).requires_grad_(False)
    engine = Inference(model, nets, args, "development-only")
    rows, audit = evaluate(engine, dev, args.seed)
    labels = np.asarray(report["labels"])
    index = CONDITIONS.index(PERTURBATION)
    replay_disagreements = {m: int((np.asarray(rows["mean_0mm"][m]) !=
                                   np.asarray(screen["predictions"][m])[:, index]).sum())
                            for m in ("frozen", "a")}
    results = dict(split="internal development, subjects 13 and 28", n=len(dev), seed=args.seed,
                   alpha=alpha, model_sha256=SHA256, bilateral=BILATERAL_SPEC,
                   mamba_sha256=hashlib.sha256((args.run/"mamba.pt").read_bytes()).hexdigest(),
                   protocol=PROTOCOLS[PERTURBATION], ids=report["dev"], labels=labels.tolist(),
                   torch=str(torch.__version__), numpy=np.__version__, device=args.device,
                   audit=audit, standard_mean_replay_disagreements=replay_disagreements,
                   notes=["Zero-to-mean uses only the corrupted input. It also fills any pre-existing "
                          "local zeros in a frame/person slot with observations.",
                          "Jitter uses one shared Gaussian draw per masked XYZ position, scaled by "
                          "sigma. Fully hidden frame/person slots are kept unchanged.",
                          "Interpret A's gain against frozen ST-GCN on the same input at each level. "
                          "Jitter sensitivity does not identify which feature the model used."],
                   **summarize(rows, labels), predictions=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, results)
    print(json.dumps({k: results[k] for k in ("n", "audit", "standard_mean_replay_disagreements",
                                               "zero_representation", "jitter_sensitivity")}, indent=2))
    print(f"Saved {args.output}", flush=True)
    if any(replay_disagreements.values()):
        raise SystemExit("Standard mean replay differs. Check the runtime before interpreting the results.")


if __name__ == "__main__":
    main()
