"""Evaluate the original ST-GCN on raw NTU60 X-Sub skeletons."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from net.st_gcn import Model


ROOT = Path(__file__).resolve().parent
RAW = Path("/root/autodl-tmp/ntu60/nturgbd_raw/nturgb+d_skeletons")
WEIGHTS = "st_gcn.ntu-xsub-300b57d4.pth"
SHA256 = "300b57d4e13805995bdda0ecae92e28c05c39b96ff84207dada79080dfc16341"
# Same subject list as tools/ntu_gendata.py, without its video dependencies.
TRAIN = {1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38}
TEST_SIZE = 16487
# SHA256 of sorted NTU60 X-Sub test IDs, joined by LF without a trailing LF.
TEST_IDS_SHA256 = "14ff88fb5dfb5799498e468c201089d5b38ac75061e6743900486d6e932f846d"
PILOT = {"gaussian_std_m": 0.02, "joint_probability": 0.2, "frame_probability": 0.2}
PROTOCOLS = {
    "clean": {"kind": "clean"},
    "gaussian": {"kind": "gaussian", "std_m": PILOT["gaussian_std_m"]},
    "joint_zero20": {"kind": "joint", "probability": PILOT["joint_probability"], "fill": "zero"},
    "joint_mean20": {"kind": "joint", "probability": 0.2, "fill": "visible_mean"},
    "joint_mean10": {"kind": "joint", "probability": 0.1, "fill": "visible_mean"},
    "joint_block20": {"kind": "joint", "probability": 0.2, "fill": "visible_mean",
                      "pattern": "one_block_per_joint_slot", "match_counts": "joint_mean20"},
    "frame_zero20": {"kind": "frame", "probability": PILOT["frame_probability"], "fill": "zero"},
    "frame_hold20": {"kind": "frame", "probability": 0.2, "fill": "previous"},
    "frame_block20": {"kind": "frame", "probability": 0.2, "fill": "previous",
                      "pattern": "one_block_per_clip", "match_counts": "frame_hold20"},
}
# Preserve the original --pilot CLI, saved keys and random streams.
LEGACY = {"joint": "joint_zero20", "frame": "frame_zero20"}


def checkpoint(path):
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Wrong X-Sub checkpoint SHA256: {path}")
        return path

    urls = [
        f"https://api.github.com/repos/open-mmlab/mmskeleton/contents/checkpoints/{WEIGHTS}",
        f"https://raw.githubusercontent.com/open-mmlab/mmskeleton/master/checkpoints/{WEIGHTS}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        print(f"Downloading {url}", flush=True)
        request = Request(url, headers={"Accept": "application/vnd.github.raw+json"})
        try:
            with urlopen(request, timeout=30) as response:
                content = response.read(16 * 1024 * 1024)
            if hashlib.sha256(content).hexdigest() != SHA256:
                raise ValueError("Unexpected checkpoint SHA256")
        except (OSError, ValueError) as error:
            print(error, flush=True)
            continue
        with path.open("xb") as file:
            file.write(content)
        return path
    raise RuntimeError(f"Download failed. Put {urls[-1]} at {path}")


def load_model(path):
    model = Model(3, 60, dict(layout="ntu-rgb+d", strategy="spatial"),
                  edge_importance_weighting=True, dropout=0.5)
    state = torch.load(checkpoint(path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    print(f"SHA256={SHA256} strict=True OK parameters={sum(p.numel() for p in model.parameters())}")
    return model.eval()


def split_samples(raw, *, training):
    if not raw.is_dir():
        raise FileNotFoundError(raw)
    excluded = ROOT / "resource/NTU-RGB-D/samples_with_missing_skeletons.txt"
    ignored = set(excluded.read_text().split())
    samples = []
    for path in sorted(raw.glob("*.skeleton")):
        if path.stem in ignored:
            continue
        match = re.fullmatch(r"S(\d{3})C00[123]P(\d{3})R00[12]A(\d{3})", path.stem)
        if not match:
            raise ValueError(f"Unexpected NTU filename: {path}")
        setup, subject, action = map(int, match.groups())
        if not (1 <= setup <= 17 and 1 <= subject <= 40 and 1 <= action <= 60):
            raise ValueError(f"Expected NTU60: {path}")
        if (subject in TRAIN) == training:
            samples.append((path, action - 1))
    return samples


def test_split(raw):
    samples = split_samples(raw, training=False)
    counts = np.bincount([label for _, label in samples], minlength=60)
    print(f"X-Sub test={len(samples)} classes={np.count_nonzero(counts)}")
    if len(samples) != TEST_SIZE or not counts.all():
        raise ValueError(f"Expected {TEST_SIZE} test samples across 60 classes. Check {raw}")
    ids = "\n".join(path.stem for path, _ in samples)
    if hashlib.sha256(ids.encode()).hexdigest() != TEST_IDS_SHA256:
        raise ValueError("Test IDs differ from the NTU60 X-Sub reference list")
    return samples


def read_xyz(path, *, dtype=np.float32):
    # Preserve file order and the first two bodies, just like tools/ntu_gendata.py.
    # Parse only XYZ to avoid constructing thousands of dictionaries per clip.
    with path.open("rb") as file:
        frames = int(file.readline())
        if not 1 <= frames <= 300:
            raise ValueError(f"Unexpected frame count {frames}: {path}")
        x = np.zeros((3, frames, 25, 2), dtype=dtype)
        for t in range(frames):
            for person in range(int(file.readline())):
                file.readline()  # body metadata
                joints = int(file.readline())
                if joints != 25:
                    raise ValueError(f"Unexpected joint count {joints}: {path}")
                rows = [file.readline().split(None, 3)[:3] for _ in range(joints)]
                if person < 2:
                    x[:, t, :, person] = np.asarray(rows, dtype=dtype).T
    if not np.isfinite(x).all() or not x.any():
        raise ValueError(f"Non-finite or empty skeleton: {path}")
    return x


def fill_visible_mean(x, valid, mask):
    """Replace masked XYZ by the visible centroid per frame and person."""
    out = x.copy()
    out[:, mask] = 0
    count = (valid & ~mask).sum(axis=1, keepdims=True)  # T,1,M
    # An entirely hidden person stays zero, never borrow the other person's joints.
    center = out.sum(axis=2, keepdims=True) / np.maximum(count, 1)
    np.copyto(out, center, where=mask[None], casting="same_kind")
    return out


def hold_frames(x, present, mask):
    """Repeat a complete observed frame, including both body slots."""
    out = x.copy()
    observed = np.flatnonzero(present & ~mask)
    if not observed.size:
        out[:, mask] = 0
        return out
    # For a leading gap only, use the first following observation.
    previous = np.searchsorted(observed, np.flatnonzero(mask)) - 1
    out[:, mask] = x[:, observed[np.maximum(previous, 0)]]
    return out


def group_in_time(valid, mask, rng):
    """Move each column's missing observations into one run on its valid timeline.

    Columns are joint/body slots for E3, or a single shared frame timeline for E4.
    Sample the start uniformly among feasible starts, without wrapping at the end.
    """
    counts = mask.sum(axis=0)
    starts = rng.integers(0, valid.sum(axis=0) - counts + 1)
    rank = valid.cumsum(axis=0) - 1
    return valid & (rank >= starts) & (rank < starts + counts)


def perturb(x, name, condition, seed):
    spec = PROTOCOLS[LEGACY.get(condition, condition)]
    return perturb_spec(x, name, spec, seed)


def perturb_spec(x, name, spec, seed):
    """Run the original sampler with an explicit protocol, without mutating PROTOCOLS."""
    kind = spec["kind"]
    # Share the original random draws across fills and nested severity levels.
    key = f"{seed}/{name}/{kind}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    valid = np.any(x != 0, axis=0)  # T,V,M
    if kind == "gaussian":
        out = x.copy()
        out[:, valid] += rng.normal(0, spec["std_m"], (3, valid.sum()))
        return out
    if kind == "joint":
        mask = valid & (rng.random(valid.shape) < spec["probability"])
        if spec.get("pattern") == "one_block_per_joint_slot":
            mask = group_in_time(valid, mask, rng)
        if spec["fill"] == "visible_mean":
            return fill_visible_mean(x, valid, mask)
        if spec["fill"] == "joint_previous":
            out = x.copy()
            for v, m in zip(*np.where(mask.any(0))):
                out[:, :, v, m] = hold_frames(x[:, :, v, m], valid[:, v, m], mask[:, v, m])
            return out
    elif kind == "frame":
        present = valid.any(axis=(1, 2))
        mask = present & (rng.random(len(valid)) < spec["probability"])
        if spec.get("pattern") == "one_block_per_clip":
            mask = group_in_time(present, mask, rng)
        if spec["fill"] == "previous":
            return hold_frames(x, present, mask)
    else:
        raise ValueError(condition)
    out = x.copy()
    out[:, mask] = 0
    return out


class Skeletons(Dataset):
    def __init__(self, samples, conditions, seed):
        self.samples = samples
        self.conditions = conditions
        self.seed = seed

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        x = read_xyz(path)
        data = {}
        for condition in self.conditions:
            clip = x if condition == "clean" else perturb(x, path.stem, condition, self.seed)
            padded = np.zeros((3, 300, 25, 2), dtype=np.float32)
            padded[:, :clip.shape[1]] = clip
            data[condition] = padded
        return data, label


@torch.inference_mode()
def evaluate(model, dataset, args):
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=args.device == "cuda")
    results = {name: [] for name in dataset.conditions}
    for step, (batch, _) in enumerate(loader):
        for name, inputs in batch.items():
            logits = model(inputs.to(args.device, non_blocking=True))
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite logits in {name} at batch {step}")
            results[name].extend(logits.argmax(1).cpu().tolist())
        if step == 0 or (step + 1) % 50 == 0:
            print(f"Evaluated {len(results[dataset.conditions[0]])}/{len(dataset)}", flush=True)
    labels = np.array([label for _, label in dataset.samples])
    top1 = {name: 100 * float(np.mean(np.array(pred) == labels)) for name, pred in results.items()}
    report = dict(n=len(dataset), seed=args.seed, sha256=SHA256, top1_pct=top1,
                  split_sha256=TEST_IDS_SHA256,
                  torch=str(torch.__version__), numpy=np.__version__, device=args.device)
    report["protocols"] = {k: PROTOCOLS[LEGACY.get(k, k)] for k in results}
    if "clean" in top1:
        report["drop_pp"] = {k: top1["clean"] - v for k, v in top1.items() if k != "clean"}
        clean_ok = np.asarray(results["clean"]) == labels
        report["paired_vs_clean"] = {}
        for name, predictions in results.items():
            if name != "clean":
                ok = np.asarray(predictions) == labels
                report["paired_vs_clean"][name] = dict(
                    correct_to_wrong=int((clean_ok & ~ok).sum()),
                    wrong_to_correct=int((~clean_ok & ok).sum()))
    if args.pilot:
        mean = sum(top1[k] for k in ("gaussian", "joint", "frame")) / 3
        report.update(pilot=PILOT, mean_corrupted_pct=mean, mean_drop_pp=top1["clean"] - mean)
    print(json.dumps(report, indent=2))
    tag = "pilot" if args.pilot else "_".join(dataset.conditions)
    output = args.output / f"{tag}_{len(dataset)}_seed{args.seed}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report.update(ids=[p.stem for p, _ in dataset.samples], labels=labels.tolist(), predictions=results)
    output.write_text(json.dumps(report) + "\n")
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "work_dir/ntu60_xsub")
    parser.add_argument("--limit", type=int, default=600, help="0 for all test samples")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pilot", action="store_true", help="Legacy pilot with zero filling")
    selection.add_argument("--conditions", nargs="+", choices=list(PROTOCOLS),
                           help="Evaluate only the specified conditions (default: clean)")
    args = parser.parse_args()
    if args.conditions and len(set(args.conditions)) != len(args.conditions):
        parser.error("Duplicate conditions")
    if not 0 <= args.limit <= TEST_SIZE:
        parser.error("Invalid sample limit")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check your PyTorch environment.")
    samples = test_split(args.raw)
    if args.limit:
        indices = np.random.default_rng(args.seed).permutation(len(samples))[:args.limit]
        samples = [samples[i] for i in indices]
    conditions = (["clean", "gaussian", "joint", "frame"] if args.pilot
                  else args.conditions or ["clean"])
    print(f"n={len(samples)} seed={args.seed} conditions={conditions} device={args.device}")
    model = load_model(args.weights).to(args.device)
    dataset = Skeletons(samples, conditions, args.seed)
    evaluate(model, dataset, args)


if __name__ == "__main__":
    main()
