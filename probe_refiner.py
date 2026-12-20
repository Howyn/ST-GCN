"""Screen input-space trajectory refinement using the original development split."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from net.pose_refiner import PoseRefiner, runs, tracks
from ntu60_eval import PROTOCOLS, RAW, ROOT, SHA256, WEIGHTS, load_model, perturb, read_xyz
from probe_data import CONDITIONS, TRAIN_HASH, ProbeClips, select_samples


WINDOW = 96
TRACKS = 4


class TrainingWindows(Dataset):
    """Draw the same trajectory windows for both variants from each mixed clip."""
    def __init__(self, samples, seed, epochs):
        self.samples, self.seed, self.epochs = samples, seed, epochs

    def __len__(self):
        return len(self.samples)

    def training_input(self, raw, name, index):
        condition = CONDITIONS[index % len(CONDITIONS)]
        return raw if condition == "clean" else perturb(raw, name, condition, self.seed)

    def __getitem__(self, index):
        path, _ = self.samples[index]
        raw = read_xyz(path)
        noisy = self.training_input(raw, path.stem, index)
        xyz, relative, valid = tracks(torch.from_numpy(noisy)[None])
        target, _, target_valid = tracks(torch.from_numpy(raw)[None])
        # Clean targets determine loss support only. Model inputs use observed values.
        rows, starts, lengths = runs(valid)
        if not len(rows):
            raise ValueError(f"No observed joints in {path}")
        rng = torch.Generator().manual_seed(self.seed * len(self.samples) + index)
        pick = torch.multinomial(lengths.float(), self.epochs * TRACKS, True, generator=rng)
        sizes = lengths[pick].clamp_max(WINDOW)
        choices = lengths[pick] - sizes + 1
        start = starts[pick] + (torch.rand(len(pick), generator=rng) * choices).long()
        time = torch.arange(WINDOW)
        col = start[:, None] + torch.minimum(time, sizes[:, None] - 1)
        row = rows[pick, None]
        points = xyz[row, col]
        windows = torch.cat((points, relative[row, col], target[row, col] - points), -1)
        supervise = (time < sizes[:, None]) & target_valid[row, col]
        return (windows.view(self.epochs, TRACKS, WINDOW, 9),
                sizes.view(self.epochs, TRACKS), supervise.view(self.epochs, TRACKS, WINDOW))


def collect(dataset, workers):
    loader = DataLoader(dataset, batch_size=32, num_workers=workers)
    cache = None
    offset = 0
    for i, batch in enumerate(loader):
        if cache is None:
            cache = [torch.empty(len(dataset), *v.shape[1:], dtype=v.dtype) for v in batch]
        for dst, src in zip(cache, batch):
            dst[offset:offset + len(src)] = src
        offset += len(batch[0])
        if i % 25 == 0 or offset == len(dataset):
            print(f"Prepared {offset}/{len(dataset)}", flush=True)
    return cache


def fit(cache, variant, args, epochs, *, make_refiner=None):
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    net = (PoseRefiner(reset=variant == "reset") if make_refiner is None else make_refiner()).to(args.device)
    params = [p for p in net.parameters() if p.requires_grad]
    print(f"{variant} trainable={sum(p.numel() for p in params)}")
    transition = getattr(net.mixer, "A_log", None)
    decay = [p for p in params if p.ndim > 1 and p is not transition]
    exempt = [p for p in params if p.ndim == 1 or p is transition]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                             {"params": exempt, "weight_decay": 0.}], lr=0.002)
    total = epochs * math.ceil(len(cache[0]) / 64)
    warmup = max(1, round(0.1 * total))
    step = 0
    for epoch in range(epochs):
        losses = []
        for ids in torch.randperm(len(cache[0]), generator=rng).split(64):
            step += 1
            progress = (step - warmup) / max(1, total - warmup)
            scale = step / warmup if step <= warmup else 0.55 + 0.45 * math.cos(math.pi * progress)
            for group in opt.param_groups:
                group["lr"] = 0.002 * scale
            windows, sizes, valid = [v[ids, epoch].flatten(0, 1).to(args.device) for v in cache]
            xyz, relative, target = windows.chunk(3, dim=-1)
            opt.zero_grad(set_to_none=True)
            delta = net(xyz, relative, sizes)
            loss_xyz = F.smooth_l1_loss(delta / 0.02, target / 0.02, reduction="none")
            loss = (loss_xyz.mean(-1) * valid).sum() / valid.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        print(f"{variant} epoch={epoch+1} loss={torch.stack(losses).mean().item():.5f}", flush=True)
    torch.save(dict(refiner=net.state_dict(), variant=variant, seed=args.seed, epochs=epochs),
               args.output / f"{variant}.pt")
    return net.eval()


def apply_correction(x, refined, alpha):
    """Scale only the learned correction. Keep the original endpoint exact."""
    if not 0 <= alpha <= 1:
        raise ValueError("Correction strength must be in [0, 1]")
    return refined if alpha == 1 else torch.lerp(x, refined, alpha)


@torch.no_grad()
def predict_views(model, nets, inputs, alpha, cached_frozen=None):
    """Shared inference for development and test. Conditions are in CONDITIONS order."""
    x = inputs.flatten(0, 1)
    # Clean is used only for computing errors on the common observation support.
    reference = inputs[:, :1].expand_as(inputs).flatten(0, 1)
    support = x.ne(0).any(1) & reference.ne(0).any(1)
    for key, net in nets.items():
        refined = x if net is None else apply_correction(x, net.refine(x), alpha)
        if key == "frozen" and cached_frozen is not None:
            prediction = cached_frozen
        else:
            logits = model(refined)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite {key} logits")
            prediction = logits.argmax(1).view(len(inputs), -1).cpu()
        distances = (refined - reference).norm(dim=1)
        error = (distances * support).flatten(1).sum(1) / support.flatten(1).sum(1).clamp_min(1)
        yield key, prediction, error.view(len(inputs), -1).cpu()


@torch.no_grad()
def evaluate(model, nets, samples, args, *, alpha=1.0):
    loader = DataLoader(ProbeClips(samples, args.seed, False), batch_size=4, num_workers=args.workers)
    labels, predictions = [], {k: [] for k in nets}
    errors = {k: [] for k in nets}
    for i, (batch, label) in enumerate(loader):
        labels.append(label)
        for key, pred, error in predict_views(model, nets, batch.to(args.device), alpha):
            predictions[key].append(pred)
            errors[key].append(error)
        if i % 50 == 0 or i + 1 == len(loader):
            print(f"Dev {min((i + 1) * 4, len(samples))}/{len(samples)}", flush=True)

    labels = torch.cat(labels)
    predictions = {k: torch.cat(v) for k, v in predictions.items()}
    acc, mm, hits = {}, {}, {}
    for key, pred in predictions.items():
        hits[key] = pred == labels[:, None]
        top1 = 100 * hits[key].double().mean(0)
        acc[key] = dict(zip(CONDITIONS, top1.tolist()), mean_corrupted=top1[1:].mean().item())
        mm[key] = dict(zip(CONDITIONS, (1000 * torch.cat(errors[key]).mean(0)).tolist()))
    summary = dict(dev_pct=acc, mean_joint_error_mm=mm)
    for key in ("reset", "frozen"):
        summary[f"mamba_minus_{key}_pp"] = {c: acc["mamba"][c] - acc[key][c] for c in acc[key]}
    a, b = hits["mamba"][:, 1:], hits["reset"][:, 1:]
    summary["paired_corrupted"] = dict(mamba_only=int((a & ~b).sum()), reset_only=int((b & ~a).sum()))
    return summary, {k: v.tolist() for k, v in predictions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "work_dir/refiner_probe")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    epochs = 1 if args.smoke else 6
    tag = f"{'smoke' if args.smoke else 'screen'}_{args.seed}"
    args.output /= tag
    args.output.mkdir(parents=True, exist_ok=True)
    fit_ids, dev = select_samples(args.raw, args.seed, args.smoke)
    manifest = dict(seed=args.seed, epochs=epochs, weights=SHA256, train_split_sha256=TRAIN_HASH,
                    protocols={k: PROTOCOLS[k] for k in CONDITIONS},
                    fit=[[p.stem, CONDITIONS[i % 4]] for i, (p, _) in enumerate(fit_ids)],
                    dev=[p.stem for p, _ in dev])
    previous = ROOT / "work_dir/mamba_probe" / (tag + "_block7") / "results.json"
    if previous.is_file():
        prior = json.loads(previous.read_text())
        for key, value in manifest.items():
            if prior[key] != value:
                raise ValueError(f"Block 7 manifest mismatch: {key}")
        print("Block 7 IDs, conditions and seeds matched.")
    model = load_model(args.weights).to(args.device).requires_grad_(False)
    cache = collect(TrainingWindows(fit_ids, args.seed, epochs), args.workers)
    nets = {"frozen": None}
    for key in ("reset", "mamba"):
        nets[key] = fit(cache, key, args, epochs)
    del cache
    summary, predictions = evaluate(model, nets, dev, args)
    report = dict(**manifest, window=WINDOW, tracks_per_clip=TRACKS, torch=str(torch.__version__),
                  summary=summary, predictions=predictions, labels=[label for _, label in dev])
    target = args.output / "results.json"
    target.write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
