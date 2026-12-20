"""Train and compare a context-based front end under fixed filling protocols."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from calibrate_refiner import load_run
from diagnose_joint_fill import normalize_local_zeros, paired
from eval_local_zero_refiner import LocalZeroInference
from eval_refiner import check_calibration, write_json
from net.context_refiner import ContextRefiner, neighbor_adjacency, neighbor_features
from net.pose_refiner import runs
from ntu60_eval import RAW, ROOT, SHA256, WEIGHTS, load_model, perturb_spec, read_xyz, test_split
from probe_data import CONDITIONS
from probe_refiner import TRACKS, WINDOW, apply_correction, collect
from train_cross_fill_refiner import NAMES, SPECS


REFERENCE_LOSS_WEIGHT = 0.25
FIXED_GAIN = 0.50
BASE_METHODS = ("stgcn", "same_preprocessing", "observable_interpolation", "old_a", "new_a",
                "new_a_fixed_gain")
JOINT_FILL_INDICES = (2, 3, 4)


class ContextWindows(Dataset):
    """Sample original-length clips and rotate the three Joint fills over epochs."""
    def __init__(self, samples, seed, epochs):
        self.samples, self.seed, self.epochs = samples, seed, epochs
        self.adjacency = neighbor_adjacency()
        self.degrees = self.adjacency.sum(1)

    def __len__(self):
        return len(self.samples)

    def window_features(self, clean, corrupted, generator):
        prepared = normalize_local_zeros(corrupted)[0]
        observed_input = torch.from_numpy(corrupted)[None]
        points = ContextRefiner.flatten_xyz(torch.from_numpy(prepared)[None])
        target = ContextRefiner.flatten_xyz(torch.from_numpy(clean)[None])
        neighbor_xyz, available = neighbor_features(observed_input, self.adjacency, self.degrees)
        neighbor_xyz = ContextRefiner.flatten_xyz(neighbor_xyz)
        available = ContextRefiner.flatten_scalar(available)
        observed = ContextRefiner.flatten_scalar(observed_input.ne(0).any(1))
        rows, starts, lengths = runs(points.ne(0).any(-1))
        if not len(rows):
            raise ValueError("No observed trajectories")
        pick = torch.multinomial(lengths.float(), TRACKS, True, generator=generator)
        sizes = lengths[pick].clamp_max(WINDOW)
        start = starts[pick] + (torch.rand(TRACKS, generator=generator) * (lengths[pick]-sizes+1)).long()
        time = torch.arange(WINDOW)
        col = start[:, None] + torch.minimum(time, sizes[:, None]-1)
        ix = rows[pick, None], col
        features = torch.cat((points[ix], neighbor_xyz[ix], target[ix],
                              available[ix][..., None], observed[ix][..., None]), dim=-1)
        return features, sizes

    def __getitem__(self, index):
        path, _ = self.samples[index]
        clean = read_xyz(path)
        condition = CONDITIONS[index % len(CONDITIONS)]
        generator = torch.Generator().manual_seed(self.seed*len(self.samples)+index)
        items = []
        corruptions = {}
        for epoch in range(self.epochs):
            if condition == "joint_block20":
                joint_index = index // len(CONDITIONS)
                spec_index = JOINT_FILL_INDICES[(joint_index+epoch) % len(JOINT_FILL_INDICES)]
            else:
                spec_index = {"clean": 0, "gaussian": 1, "frame_block20": 5}[condition]
            if spec_index not in corruptions:
                spec = SPECS[spec_index]["protocol"]
                corruptions[spec_index] = clean if spec["kind"] == "clean" else perturb_spec(
                    clean, path.stem, spec, self.seed)
            items.append(self.window_features(clean, corruptions[spec_index], generator))
        return tuple(torch.stack(field) for field in zip(*items))


def train(cache, variant, args, epochs, checkpoint):
    torch.manual_seed(args.seed)
    shuffler = torch.Generator().manual_seed(args.seed)
    net = ContextRefiner(variant).to(args.device)
    print(f"{variant} parameters={sum(p.numel() for p in net.parameters())}", flush=True)
    decay, exempt = [], []
    for name, parameter in net.named_parameters():
        (exempt if parameter.ndim == 1 or name.endswith("A_log") else decay).append(parameter)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                                    {"params": exempt, "weight_decay": 0.0}], lr=0.002)
    total = epochs * math.ceil(len(cache[0])/64)
    warmup = max(1, round(0.1*total))
    step = 0
    for epoch in range(epochs):
        losses = []
        for indices in torch.randperm(len(cache[0]), generator=shuffler).split(64):
            step += 1
            progress = (step-warmup) / max(1, total-warmup)
            scale = step/warmup if step <= warmup else 0.55 + 0.45*math.cos(math.pi * progress)
            for group in optimizer.param_groups:
                group["lr"] = 0.002*scale
            packed, lengths = (a[indices, epoch].flatten(0, 1).to(args.device) for a in cache)
            xyz, neighbors, target, availability, observed = packed.split((3, 3, 3, 1, 1), dim=-1)
            optimizer.zero_grad(set_to_none=True)
            output, reference, usable = net(xyz, neighbors, availability.squeeze(-1),
                                             observed.squeeze(-1), lengths)
            support = usable & target.ne(0).any(-1)
            error = F.smooth_l1_loss(output/0.02, target/0.02, reduction="none").mean(-1)
            context_error = F.smooth_l1_loss(reference/0.02, target/0.02, reduction="none").mean(-1)
            loss = ((error+REFERENCE_LOSS_WEIGHT*context_error)*support).sum() / support.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        print(f"{variant} epoch={epoch+1}/{epochs} loss={torch.stack(losses).mean().item():.5f}", flush=True)
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(checkpoint)
    return net.eval()


def interpolate_local_zeros(raw, prepared):
    """Interpolate observable joint gaps within a contiguous observed person segment."""
    _, _, t, _, _ = raw.shape
    valid = raw.ne(0).any(1)
    person_present = valid.any(2, keepdim=True)
    time = torch.arange(t, device=raw.device)[None, :, None, None]
    previous = torch.where(valid, time, -1).cummax(dim=1).values
    following = torch.where(valid, time, t).flip([1]).cummin(dim=1).values.flip([1])
    # A whole-person gap separates tracks and can never be used as an anchor.
    segment = (~person_present).long().cumsum(dim=1)
    left_index = previous.clamp_min(0)
    right_index = following.clamp_max(t-1)
    tags = segment.expand_as(valid)
    has_left = (previous >= 0) & (tags.gather(1, left_index) == tags)
    has_right = (following < t) & (tags.gather(1, right_index) == tags)
    left = raw.gather(2, left_index[:, None].expand_as(raw))
    right = raw.gather(2, right_index[:, None].expand_as(raw))
    weight = ((time-previous)/(following-previous).clamp_min(1)).clamp(0, 1)
    estimate = torch.where(has_left[:, None], left, right)
    estimate = torch.where((has_left & has_right)[:, None], torch.lerp(left, right, weight[:, None]),
                           estimate)
    missing = ~valid & person_present & (has_left | has_right)
    return torch.where(missing[:, None], estimate, prepared)


class ContextInference(LocalZeroInference):
    def forward(self, x, names, fixed):
        raw, prepared = (part.contiguous() for part in x.split(3, dim=1))
        baseline_inputs = {"stgcn": raw, "same_preprocessing": prepared,
                           "observable_interpolation": interpolate_local_zeros(raw, prepared)}
        predictions = {}
        for name in names:
            if name in baseline_inputs:
                model_input = baseline_inputs[name]
            elif name == "old_a":
                model_input = apply_correction(prepared, self.nets["old"].refine(prepared), self.args.alpha)
            else:
                model = "gru" if name == "gru_control" else "mamba"
                gain = FIXED_GAIN if name == "new_a_fixed_gain" else None
                model_input = self.nets[model].refine(raw, prepared, fixed_gain=gain)
            logits = self.model(model_input)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite logits for {name}")
            predictions[name] = logits.argmax(1).cpu()
        return predictions


def summarize(rows, labels):
    labels = np.asarray(labels)
    comparisons = [(name, "same_preprocessing") for name in rows
                   if name not in ("stgcn", "same_preprocessing")]
    comparisons.extend([("same_preprocessing", "stgcn"), ("new_a", "old_a"),
                        ("new_a", "observable_interpolation"),
                        ("new_a", "new_a_fixed_gain"), ("new_a", "stgcn")])
    if "gru_control" in rows:
        comparisons.append(("new_a", "gru_control"))
    results = {}
    for i, c in enumerate(NAMES):
        preds = {name: data[:, i] for name, data in rows.items()}
        results[c] = dict(top1_pct={name: 100*int((pred == labels).sum())/len(labels)
                                    for name, pred in preds.items()},
                          paired={f"{left}_minus_{right}": paired(preds[left], preds[right], labels)
                                  for left, right in comparisons})
    return results


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026")
    parser.add_argument("--out", type=Path, default=ROOT/"work_dir/context_refiner_2026")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--with-gru", action="store_true")
    parser.add_argument("--full", action="store_true", help="Also evaluate on the fixed NTU60 X-Sub test split.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if args.out.resolve() == args.run.resolve():
        parser.error("Select a separate output directory.")
    args.device = "cuda"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    report, dev, old_nets = load_run(args)
    args.alpha = check_calibration(report, json.loads((args.run/"calibration.json").read_bytes()))
    epochs = report["epochs"]
    fit_samples = [(args.raw/(stem+".skeleton"), int(stem[-3:])-1) for stem, _ in report["fit"]]
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema=1, seed=args.seed, epochs=epochs, alpha_old=args.alpha, fixed_gain=FIXED_GAIN,
                    reference_loss_weight=REFERENCE_LOSS_WEIGHT, tracks=TRACKS, window=WINDOW,
                    weights=SHA256, old_sha256=digest(args.run/"mamba.pt"), fit=report["fit"],
                    dev=report["dev"], specs=SPECS, torch=str(torch.__version__), numpy=np.__version__,
                    gpu=torch.cuda.get_device_name())
    manifest_path = args.out/"manifest.json"
    variants = ("mamba", "gru") if args.with_gru else ("mamba",)
    if manifest_path.exists():
        if json.loads(manifest_path.read_bytes()) != manifest:
            parser.error("Existing run uses different settings. Select a new --out.")
    else:
        if any((args.out/f"{variant}.pt").exists() for variant in ("mamba", "gru")):
            parser.error("Output contains checkpoints without a manifest.")
        write_json(manifest_path, manifest)
    nets = {"old": old_nets["mamba"]}
    del old_nets
    cache = None
    hashes = {"old": manifest["old_sha256"]}
    for variant in variants:
        checkpoint = args.out/f"{variant}.pt"
        if checkpoint.exists():
            net = ContextRefiner(variant).to(args.device)
            net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            print(f"Reusing {checkpoint}", flush=True)
        else:
            if cache is None:
                cache = collect(ContextWindows(fit_samples, args.seed, epochs), args.workers)
            net = train(cache, variant, args, epochs, checkpoint)
        hashes[variant] = digest(checkpoint)
        nets[variant] = net.eval()
    del cache
    model = load_model(args.weights).cuda().requires_grad_(False)
    methods = BASE_METHODS + (("gru_control",) if args.with_gru else ())
    fingerprint = hashlib.sha256(manifest_path.read_bytes()+json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    engine = ContextInference(model, nets, args, fingerprint)
    suffix = "_with_gru" if args.with_gru else ""
    splits = [("development", dev)]
    if args.full:
        splits.append(("xsub_test", test_split(args.raw)))
    for split, samples in splits:
        artifact = split+suffix
        rows = engine.run(artifact, samples, SPECS, methods)
        result = dict(split=split, n=len(samples), seed=args.seed, checkpoint_sha256=hashes,
                      params={name: sum(p.numel() for p in net.parameters()) for name, net in nets.items()},
                      conditions=summarize(rows, [label for _, label in samples]))
        write_json(args.out/(artifact+".json"), result)
        print(json.dumps(result, indent=2), flush=True)
        print(f"Saved {args.out/(artifact+'.json')}", flush=True)


if __name__ == "__main__":
    main()
