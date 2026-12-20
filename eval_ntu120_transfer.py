"""Locked transfer check on novel NTU120 actions and subjects absent from NTU60."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from calibrate_refiner import load_run
from eval_bilateral import check_screen
from eval_refiner import write_json
from ntu60_eval import RAW, ROOT, SHA256, WEIGHTS, load_model
from probe_sg import BILATERAL_SPEC
from supplement import digest, read
from supplement_stats import METHODS, paired_bootstrap, scores
from supplement_views import STANDARD, Inference


# NTU120 C-Sub training IDs, further restricted to subjects absent from NTU60.
TRAIN_SUBJECTS = frozenset((45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59,
                            70, 74, 78, 80, 81, 82, 83, 84, 85, 86, 89, 91, 92,
                            93, 94, 95, 97, 98, 100, 103))
FILENAME = re.compile(r"S(\d{3})C00[123]P(\d{3})R00[12]A(\d{3})")
MISSING_URL = ("https://raw.githubusercontent.com/shahroudy/NTURGB-D/master/Matlab/"
               "NTU_RGBD120_samples_with_missing_skeletons.txt")
PROBE_N_PER_CLASS = 64
RIDGE = 0.1
PAIR = ("ab", "frozen")
PRIMARY = ("gaussian", "joint_block20")


def missing_ids(content):
    ids = set(re.findall(r"S\d{3}C00[123]P\d{3}R00[12]A\d{3}", content))
    if len(ids) != 535:
        raise ValueError(f"Expected the official list of 535 invalid skeleton IDs, got {len(ids)}")
    return ids


def collect_splits(root, ignored, source_ids):
    if not root.is_dir():
        raise FileNotFoundError(f"Extract NTU120 .skeleton files under {root} or pass --ntu120")
    candidates = {}
    setups = set()
    source_subjects = {int(stem[9:12]) for stem in source_ids}
    for path in root.rglob("*.skeleton"):
        match = FILENAME.fullmatch(path.stem)
        if match is None:
            continue
        setup, subject, action = map(int, match.groups())
        if not (18 <= setup <= 32 and 61 <= action <= 120):
            continue
        setups.add(setup)
        if not 41 <= subject <= 106 or path.stem in ignored:
            continue
        if path.stem in source_ids or subject in source_subjects:
            raise ValueError(f"NTU60 overlap: {path.stem}")
        if path.stem in candidates:
            raise ValueError(f"Duplicate NTU120 identifier: {path.stem}. Point --ntu120 at one copy.")
        candidates[path.stem] = (path, subject, action-61)
    if setups != set(range(18, 33)):
        absent = sorted(set(range(18, 33))-setups)
        raise ValueError(f"Missing raw added setups {absent} under {root}")
    probe_candidates, test = [[] for _ in range(60)], []
    for stem in sorted(candidates):
        path, subject, label = candidates[stem]
        if subject in TRAIN_SUBJECTS:
            probe_candidates[label].append(path)
        else:
            test.append((path, label))
    if any(len(group) < PROBE_N_PER_CLASS for group in probe_candidates) or len({y for _, y in test}) != 60:
        raise ValueError("The eligible raw corpus must cover all 60 actions in both subject partitions.")
    # Hash rank is fixed before scores so file placement and directory order cannot affect selection.
    fit = []
    for label, group in enumerate(probe_candidates):
        ranked = sorted(group, key=lambda path: hashlib.sha256(f"2026/{path.stem}".encode()).digest())
        fit.extend((path, label) for path in ranked[:PROBE_N_PER_CLASS])
    return fit, test


def embeddings(backbone, x):
    fmap = backbone.forward_features(x)
    pooled = F.avg_pool2d(fmap, fmap.shape[2:])
    return pooled.view(x.size(0), x.size(-1), -1).mean(1)


class RidgeClassifier(nn.Module):
    def __init__(self, backbone, center, scale, coef, intercept):
        super().__init__()
        self.backbone = backbone
        for name, value in dict(center=center, scale=scale, coef=coef, intercept=intercept).items():
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))

    def forward(self, x):
        z = (embeddings(self.backbone, x)-self.center)/self.scale
        return z @ self.coef + self.intercept


@torch.no_grad()
def fit_probe(model, fit, args):
    features = []
    loader = Inference(model, {}, args, "").loader(fit, STANDARD[:1])
    done = 0
    for batch in loader:
        features.append(embeddings(model, batch[:, 0].cuda()).cpu().numpy())
        done += len(batch)
        if done % 800 == 0 or done == len(fit):
            print(f"Encoded clean probe fit {done}/{len(fit)}", flush=True)
    x = np.concatenate(features).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite clean training embedding")
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-6)
    z = (x-center)/scale
    targets = np.eye(60, dtype=np.float64)[[label for _, label in fit]]
    intercept = targets.mean(axis=0)
    # Minimize mean squared error plus a fixed L2 penalty; fit on clean only.
    lhs = z.T @ z / len(z) + RIDGE * np.eye(z.shape[1])
    coef = np.linalg.solve(lhs, z.T @ (targets-intercept) / len(z))
    return dict(center=center.tolist(), scale=scale.tolist(), coef=coef.tolist(), intercept=intercept.tolist())


def load_missing(args):
    path = args.missing if args.missing is not None else args.out/"ntu120_missing.txt"
    if path.exists():
        return missing_ids(path.read_text(encoding="utf-8")), path
    if args.missing is not None:
        raise FileNotFoundError(path)
    try:
        with urlopen(MISSING_URL, timeout=30) as response:
            content = response.read().decode("utf-8")
    except OSError as e:
        raise RuntimeError(f"Download the official list from {MISSING_URL} and use --missing") from e
    ignored = missing_ids(content)
    path.write_text(content, encoding="utf-8")
    return ignored, path


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ntu120", type=Path, default=Path("/root/autodl-tmp/ntu120"))
    parser.add_argument("--raw", type=Path, default=RAW, help="Original NTU60 raw skeletons.")
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026")
    parser.add_argument("--out", type=Path, default=ROOT/"work_dir/ntu120_locked_transfer_2026")
    parser.add_argument("--missing", type=Path, help="Local official NTU120 missing-skeleton list.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--audit-only", action="store_true", help="Check data and lock the protocol without inference.")
    args = parser.parse_args()
    if args.out.resolve() == args.run.resolve():
        parser.error("Select a separate output directory.")
    if not args.audit_only and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    args.device = "cpu" if args.audit_only else "cuda"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    report, _, nets = load_run(args)
    bilateral_path = args.run/"bilateral_dev.json"
    calibration_path = args.run/"calibration.json"
    args.alpha = check_screen(report, read(calibration_path), read(bilateral_path))
    if args.seed != 2026 or args.alpha != 0.5:
        raise ValueError("Require the original seed and fixed repair strength")
    args.out.mkdir(parents=True, exist_ok=True)
    ignored, missing_path = load_missing(args)
    source_ids = {p.stem for p in args.raw.glob("*.skeleton")}
    source_ids.update(stem for stem, _ in report["fit"])
    source_ids.update(report["dev"])
    fit, test = collect_splits(args.ntu120, ignored, source_ids)
    fit_ids = [path.stem for path, _ in fit]
    test_ids = [path.stem for path, _ in test]
    protocol = dict(
        schema=1, scope="NTU120 novel-class transfer subset, not the original NTU60 classifier or full NTU120 C-Sub",
        setup_range=[18, 32], subject_range=[41, 106], action_range=[61, 120],
        fit_rule="NTU120 C-Sub training subjects, first 64 per class ranked by SHA256 of 2026/stem",
        test_rule="all eligible held-out C-Sub subjects", fit_ids=fit_ids, test_ids=test_ids,
        fit_subjects=sorted({int(s[9:12]) for s in fit_ids}),
        test_subjects=sorted({int(s[9:12]) for s in test_ids}),
        source_overlap_counts=dict(recordings=0, subjects=0), missing_sha256=digest(missing_path),
        weight_hashes=dict(backbone=SHA256, mamba=digest(args.run/"mamba.pt"),
                           calibration=digest(calibration_path), bilateral_screen=digest(bilateral_path)),
        filter=BILATERAL_SPEC, alpha=args.alpha, perturbations=STANDARD,
        probe=dict(fit_conditions=["clean"], feature="frozen final ST-GCN global pool",
                   ridge_alpha=RIDGE, standardization="fit subjects only"),
        methods=list(METHODS), primary_pair=list(PAIR), primary_conditions=list(PRIMARY),
        success_rule="positive subject-cluster 95% CI lower bound for both primary conditions; clean point loss <=1 pp")
    lock = args.out/"locked_protocol.json"
    if lock.exists():
        if read(lock) != protocol:
            parser.error("The locked protocol differs from the current files. Check the source files.")
    else:
        if any((args.out/name).exists() for name in ("linear_probe.json", "cache", "transfer.json")):
            parser.error("Output exists without a locked protocol.")
        write_json(lock, protocol)
    print(f"Protocol locked: fit {len(fit)} clips / {len(protocol['fit_subjects'])} subjects, "
          f"test {len(test)} clips / {len(protocol['test_subjects'])} subjects", flush=True)
    print(f"Protocol SHA256: {digest(lock)}", flush=True)
    if args.audit_only:
        return

    del nets["reset"]
    model = load_model(args.weights).cuda().requires_grad_(False)
    probe_path = args.out/"linear_probe.json"
    if not probe_path.exists():
        probe = fit_probe(model, fit, args)
        write_json(probe_path, dict(protocol_sha256=digest(lock), **probe))
    probe = read(probe_path)
    if probe.pop("protocol_sha256") != digest(lock):
        raise ValueError("Classifier was fitted under a different protocol")
    model_with_probe = RidgeClassifier(model, **probe).cuda().eval()
    runtime = dict(torch=str(torch.__version__), numpy=np.__version__, gpu=torch.cuda.get_device_name())
    fingerprint = hashlib.sha256((digest(lock)+digest(probe_path)+json.dumps(runtime)).encode()).hexdigest()
    engine = Inference(model_with_probe, nets, args, fingerprint)
    rows = engine.run("locked_transfer", test, STANDARD, METHODS)
    labels = np.asarray([label for _, label in test])
    intervals = paired_bootstrap(rows, labels, test_ids, pairs=(PAIR,))
    comparison = intervals["comparisons"]["ab_minus_frozen"]
    primary = {name: comparison[name] for name in PRIMARY}
    passed = all(value["subject_ci95_pp"][0] > 0 for value in primary.values()) and (
        int(((rows["ab"][:, 0] == labels).sum()-(rows["frozen"][:, 0] == labels).sum()))*100 >= -len(labels))
    result = dict(protocol_sha256=digest(lock), classifier_sha256=digest(probe_path), runtime=runtime,
                  n_fit=len(fit), n_test=len(test), primary=primary, clean=comparison["clean"],
                  meets_locked_criteria=passed, top1_pct=scores(rows, labels), intervals=intervals,
                  claim_scope=protocol["scope"])
    destination = args.out/"transfer.json"
    write_json(destination, result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
