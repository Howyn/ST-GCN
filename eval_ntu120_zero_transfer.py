"""Evaluate observable zero-to-mean conversion with the previously locked NTU120 classifier."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from calibrate_refiner import load_run
from eval_local_zero_refiner import LocalZeroInference, SPECS, report_conditions
from eval_ntu120_transfer import RidgeClassifier, collect_splits, missing_ids
from eval_refiner import check_calibration, write_json
from ntu60_eval import RAW, ROOT, SHA256, WEIGHTS, load_model
from supplement import digest, read


METHODS = ("stgcn", "local_mean_stgcn", "local_mean_a_stgcn")
CONDITIONS = ("clean", "joint_zero20")
PAIRS = {
    "preprocessing_minus_stgcn": (METHODS[1], METHODS[0]),
    "a_minus_same_preprocessing": (METHODS[2], METHODS[1]),
    "pipeline_minus_stgcn": (METHODS[2], METHODS[0]),
}
SCOPE = ("Previously evaluated NTU120 held-out subjects and novel actions under a new synthetic "
         "zero-fill condition. This is a locked follow-up, not a new cohort or blind test.")


def cluster_intervals(rows, labels, ids, seed=2026, repeats=10000):
    """Resample subjects, preserving paired methods and both views of every sequence."""
    subjects, indices, sizes = np.unique([stem[9:12] for stem in ids], return_inverse=True,
                                         return_counts=True)
    if len(subjects) < 2:
        raise ValueError("At least two held-out subjects are required.")
    correct = {method: rows[method] == labels[:, None] for method in METHODS}
    sampled = np.random.default_rng(seed).integers(len(subjects), size=(repeats, len(subjects)))
    denominators = sizes[sampled].sum(1)
    intervals = {condition: {} for condition in CONDITIONS}
    for comparison, (left, right) in PAIRS.items():
        changes = correct[left].astype(np.int8) - correct[right]
        sums = np.zeros((len(subjects), len(CONDITIONS)), dtype=np.int64)
        np.add.at(sums, indices, changes)
        draws = 100 * sums[sampled].sum(1) / denominators[:, None]
        for condition, limits in zip(CONDITIONS, np.percentile(draws, (2.5, 97.5), axis=0).T):
            intervals[condition][comparison] = limits.tolist()
    return intervals


def verify_prior(args, report):
    lock_path = args.transfer / "locked_protocol.json"
    classifier_path = args.transfer / "linear_probe.json"
    missing_path = args.missing or args.transfer / "ntu120_missing.txt"
    lock = read(lock_path)
    classifier = read(classifier_path)
    hashes = {
        "prior_protocol": digest(lock_path), "classifier": digest(classifier_path),
        "missing": digest(missing_path), "mamba": digest(args.run / "mamba.pt"),
        "calibration": digest(args.run / "calibration.json"),
    }
    if classifier.pop("protocol_sha256") != hashes["prior_protocol"]:
        raise ValueError("The existing classifier belongs to a different protocol.")
    for name in ("mamba", "calibration"):
        if lock["weight_hashes"][name] != hashes[name]:
            raise ValueError(f"Original transfer {name} differs from current artifacts.")
    if lock["weight_hashes"]["backbone"] != SHA256 or lock["missing_sha256"] != hashes["missing"]:
        raise ValueError("Backbone or official missing-skeleton list differs from the prior transfer.")
    source_ids = {path.stem for path in args.raw.glob("*.skeleton")}
    source_ids.update(stem for stem, _ in report["fit"])
    source_ids.update(report["dev"])
    fit, test = collect_splits(args.ntu120, missing_ids(missing_path.read_text(encoding="utf-8")),
                               source_ids)
    if ([p.stem for p, _ in fit] != lock["fit_ids"] or
            [p.stem for p, _ in test] != lock["test_ids"]):
        raise ValueError("Raw NTU120 data does not reproduce the original fit and held-out IDs.")
    return test, classifier, hashes


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ntu120", type=Path, default=Path("/root/autodl-tmp/ntu120"))
    parser.add_argument("--raw", type=Path, default=RAW, help="Raw NTU60 skeletons for manifest checks.")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT / "work_dir/refiner_probe/screen_2026")
    parser.add_argument("--transfer", type=Path, default=ROOT / "work_dir/ntu120_locked_transfer_2026")
    parser.add_argument("--missing", type=Path, help="Original official NTU120 missing-skeleton list.")
    parser.add_argument("--out", type=Path, default=ROOT / "work_dir/ntu120_zero_transfer_2026")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--audit-only", action="store_true", help="Check and lock artifacts without inference.")
    args = parser.parse_args()
    if args.out.resolve() in (args.run.resolve(), args.transfer.resolve()):
        parser.error("Use a separate output directory.")
    if not args.audit_only and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    args.device = "cpu" if args.audit_only else "cuda"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    report, _, nets = load_run(args)
    alpha = check_calibration(report, read(args.run / "calibration.json"))
    test, classifier, hashes = verify_prior(args, report)
    ids = [path.stem for path, _ in test]
    labels = np.asarray([label for _, label in test])
    protocol = dict(scope=SCOPE, hashes=hashes, backbone_sha256=SHA256, alpha=alpha,
                    seed=args.seed, methods=list(METHODS), conditions=list(CONDITIONS),
                    specs=SPECS, test_ids=ids, labels=labels.tolist(),
                    primary_contrast="joint_zero20: a_minus_same_preprocessing",
                    interpretation="Positive transfer supported if subject-cluster CI lower bound is above zero.",
                    preprocessing="Fill local XYZ zeros with the same-frame same-person observed mean. "
                                  "Keep empty person slots zero. Use only the observed input.",
                    clean_check="Runs preprocessing and the same A on clean inputs as well.")
    lock = args.out / "protocol.json"
    args.out.mkdir(parents=True, exist_ok=True)
    if lock.exists():
        if read(lock) != protocol:
            parser.error("The output directory contains a different protocol.")
    else:
        if (args.out / "result.json").exists() or (args.out / "cache").exists():
            parser.error("Output exists without its protocol file.")
        write_json(lock, protocol)
    n_subjects = len({stem[9:12] for stem in ids})
    print(f"Locked follow-up: {len(ids)} sequences / {n_subjects} subjects. SHA256 {digest(lock)}", flush=True)
    if args.audit_only:
        return

    runtime = dict(torch=str(torch.__version__), numpy=np.__version__, gpu=torch.cuda.get_device_name())
    meta = dict(protocol_sha256=digest(lock), runtime=runtime, n=len(ids), n_subjects=n_subjects,
                seed=args.seed, alpha=alpha, scope=SCOPE)
    destination = args.out / "result.json"
    if destination.exists():
        result = read(destination)
        if result["meta"] != meta:
            parser.error("The existing result uses a different configuration or runtime.")
    else:
        del nets["reset"]
        model = load_model(args.weights).cuda().requires_grad_(False)
        model = RidgeClassifier(model, **classifier).cuda().eval()
        engine = LocalZeroInference(model, nets, args, json.dumps(meta, sort_keys=True))
        rows = engine.run("held_out_zero", test, SPECS, METHODS)
        conditions = report_conditions(rows, labels)
        intervals = cluster_intervals(rows, labels, ids)
        for condition, comparisons in intervals.items():
            for comparison, limits in comparisons.items():
                conditions[condition][comparison]["subject_ci95_pp"] = limits
        primary = conditions["joint_zero20"]["a_minus_same_preprocessing"]
        result = dict(meta=meta, conditions=conditions, bootstrap_repeats=10000,
                      positive_increment_supported=primary["subject_ci95_pp"][0] > 0)
        write_json(destination, result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
