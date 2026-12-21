"""Stratify unmodified NTU60 recordings by native tracking quality, then compare ST-GCN and A+B."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from calibrate_refiner import load_run
from diagnose_joint_fill import paired
from eval_bilateral import check_screen, validate_rows
from eval_refiner import write_json
from net.utils.graph import Graph
from ntu60_eval import RAW, ROOT, SHA256, TEST_IDS_SHA256, WEIGHTS, load_model, test_split
from probe_data import CONDITIONS
from probe_sg import BILATERAL_SPEC
from supplement import digest, read
from supplement_views import STANDARD, Inference


METHODS = ("frozen", "ab")
SEED = 2026
REPEATS = 10000
MIN_TRACK_FRAMES = 10
RELATIVE_BONE_DEVIATION = 0.30
QUANTILE = 0.90
# Use the 20 trunk and limb connections. Exclude the four hand-tip and thumb links.
BONES = np.asarray([(i, j) for i, j in Graph(layout="ntu-rgb+d").edge
                    if i != j and max(i, j) <= 20])


def audit_clip(path):
    counts = np.zeros(3, dtype=np.int64)
    tracks = {}
    with path.open("rb") as file:
        frames = int(file.readline())
        if not 1 <= frames <= 300:
            raise ValueError(f"Unexpected frame count in {path}")
        for _ in range(frames):
            for slot in range(int(file.readline())):
                body_id = file.readline().split(None, 1)[0]
                joints = int(file.readline())
                if joints != 25:
                    raise ValueError(f"Unexpected joint count in {path}")
                lines = [file.readline() for _ in range(joints)]
                if slot >= 2:
                    continue
                fields = [line.split() for line in lines]
                points = np.asarray([row[:3] for row in fields], dtype=np.float32)
                states = np.asarray([int(row[-1]) for row in fields])
                if not np.isfinite(points).all() or not np.isin(states, (0, 1, 2)).all():
                    raise ValueError(f"Invalid joint coordinates or tracking states in {path}")
                counts += np.bincount(states, minlength=3)
                left, right = points[BONES[:, 0]], points[BONES[:, 1]]
                usable = left.any(1) & right.any(1)
                lengths = np.linalg.norm(left - right, axis=1)
                tracks.setdefault(body_id, []).append(np.where(usable & (lengths > 0), lengths, np.nan))
    outliers = total = 0
    for values in tracks.values():
        lengths = np.asarray(values)
        valid = np.isfinite(lengths)
        enough = valid.sum(0) >= MIN_TRACK_FRAMES
        if enough.any():
            lengths = lengths[:, enough]
            medians = np.nanmedian(lengths, axis=0)
            outliers += int((np.abs(lengths - medians) > RELATIVE_BONE_DEVIATION * medians).sum())
            total += int(valid[:, enough].sum())
    return [*counts.tolist(), outliers, total]


class TrackingAudit(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return np.asarray(audit_clip(self.samples[index][0]), dtype=np.int64)


def choose_group(counts, ids):
    subjects = np.asarray([stem[9:12] for stem in ids])
    present = counts[:, :3].sum(1)
    choices = []
    if np.count_nonzero(counts[:, :3].sum(0)) >= 2:
        choices.append(("kinect_tracking_state", counts[:, 0] + counts[:, 1], present))
    choices.append(("bone_length_variation_proxy", counts[:, 3], counts[:, 4]))
    for name, numerator, denominator in choices:
        known = denominator > 0
        if not known.any():
            continue
        ratio = np.divide(numerator, denominator, out=np.zeros(len(ids)), where=known)
        cutoff = float(np.quantile(ratio[known], QUANTILE))
        high = known & (ratio >= cutoff)
        if cutoff > 0 and high.sum() < known.sum() and len(set(subjects[high])) >= 2:
            return name, cutoff, high
    raise ValueError("Neither native tracking states nor the fixed geometry proxy defines a usable subgroup.")


def annotate_predictions(args, samples, ids, labels, settings):
    source = args.run / "bilateral_xsub.json"
    if source.is_file():
        saved = read(source)
        for k, v in settings.items():
            if saved["manifest"][k] != v:
                raise ValueError(f"Original prediction manifest mismatch: {k}")
        if saved["done"] != len(ids) or saved["ids"] != ids or saved["labels"] != labels.tolist():
            raise ValueError("Original prediction rows do not match NTU60 X-Sub.")
        for method in METHODS:
            validate_rows(saved["predictions"][method], len(ids), method)
        return ({m: np.asarray(saved["predictions"][m])[:, CONDITIONS.index("clean")] for m in METHODS},
                f"Reused unperturbed test predictions from {source.name}", digest(source))

    if not torch.cuda.is_available():
        raise ValueError("Original predictions are missing and CUDA is unavailable for recomputation.")
    args.device = "cuda"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    report, _, nets = load_run(args)
    check_screen(report, read(args.run / "calibration.json"), read(args.run / "bilateral_dev.json"))
    model = load_model(args.weights).cuda().requires_grad_(False)
    with torch.no_grad():
        engine = Inference(model, nets, args, json.dumps(settings, sort_keys=True))
        scores = engine.run("native_clean", samples, STANDARD[:1], METHODS)
    return {m: scores[m][:, 0] for m in METHODS}, "Recomputed unperturbed test predictions", None


def group_summary(predictions, labels, ids, selected):
    sub_labels = labels[selected]
    baseline, ab = (predictions[m][selected] for m in METHODS)
    delta = (ab == sub_labels).astype(np.int8) - (baseline == sub_labels)
    subjects, index, sizes = np.unique(np.asarray([s[9:12] for s in ids])[selected],
                                       return_inverse=True, return_counts=True)
    by_subject = np.bincount(index, weights=delta)
    draws = np.random.default_rng(SEED).integers(len(subjects), size=(REPEATS, len(subjects)))
    values = 100 * by_subject[draws].sum(1) / sizes[draws].sum(1)
    return dict(n=len(sub_labels), n_subjects=len(subjects), n_classes=len(set(sub_labels)),
                top1_pct={m: float(100 * (predictions[m][selected] == sub_labels).mean()) for m in METHODS},
                ab_minus_frozen=paired(ab, baseline, sub_labels),
                subject_ci95_pp=np.percentile(values, (2.5, 97.5)).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT / "work_dir/refiner_probe/screen_2026")
    parser.add_argument("--out", type=Path, default=ROOT / "work_dir/native_tracking_2026")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.out.resolve() == args.run.resolve():
        parser.error("Use a separate output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    samples = test_split(args.raw)
    ids = [p.stem for p, _ in samples]
    labels = np.asarray([y for _, y in samples])
    loader = DataLoader(TrackingAudit(samples), batch_size=16, num_workers=args.workers)
    # Copy each batch into process-local memory instead of retaining transport buffers.
    counts = np.empty((len(samples), 5), dtype=np.int64)
    done = 0
    for batch in loader:
        stop = done + len(batch)
        counts[done:stop] = batch.numpy()
        done = stop
        if done % 800 == 0 or done == len(samples):
            print(f"Audited native tracking {done}/{len(samples)}", flush=True)
    name, cutoff, high = choose_group(counts, ids)
    settings = dict(seed=SEED, alpha=0.5, stgcn=SHA256, split=TEST_IDS_SHA256,
                    refiners={n: digest(args.run / f"{n}.pt") for n in ("mamba", "reset")},
                    filter=BILATERAL_SPEC, conditions=list(CONDITIONS),
                    screen_sha256=digest(args.run / "bilateral_dev.json"))
    design = dict(scope="Retrospective subgroup of the existing, unperturbed NTU60 X-Sub test set.",
                  settings=settings, grouping=name, cutoff=cutoff, quantile=QUANTILE,
                  tie_rule="Include clips at the cutoff. Grouping does not read predictions.",
                  state_counts=dict(zip(("not_tracked", "inferred", "tracked"),
                                        counts[:, :3].sum(0).tolist())),
                  proxy=dict(relative_bone_deviation=RELATIVE_BONE_DEVIATION, min_frames=MIN_TRACK_FRAMES,
                             description="Recorded trunk/limb bone lengths deviating from their body-ID median."),
                  input_rule="Unmodified coordinates, no perturbation. Metadata/geometry only stratifies clips.",
                  high_ids=[stem for stem, keep in zip(ids, high) if keep])
    lock = args.out / "protocol.json"
    if lock.exists() and read(lock) != design:
        parser.error("This directory has a different subgroup protocol.")
    write_json(lock, design)
    predictions, source, source_hash = annotate_predictions(args, samples, ids, labels, settings)
    result = dict(protocol_sha256=digest(lock), grouping=name, cutoff=cutoff,
                  state_counts=design["state_counts"], predictions_source=source,
                  predictions_sha256=source_hash, bootstrap_seed=SEED, bootstrap_repeats=REPEATS,
                  all=group_summary(predictions, labels, ids, np.ones(len(ids), dtype=bool)),
                  low_tracking_quality=group_summary(predictions, labels, ids, high))
    path = args.out / "result.json"
    if path.exists() and read(path) != result:
        parser.error("Existing results differ. Use another directory for a separate run.")
    write_json(path, result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
