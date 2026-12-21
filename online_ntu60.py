"""Independent development, lock, and test entry point for causal NTU60 X-Sub."""
import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from net.online_st_gcn import OnlineSTGCN, PART_VARIANTS, RESIDUAL_SCALE, RESIDUAL_VARIANTS
from ntu60_eval import RAW, ROOT, TEST_IDS_SHA256, read_xyz, split_samples, test_split


DEV_SUBJECTS = (8, 14, 27, 35)
CONDITIONS = ("clean", "gaussian", "joint_block_zero", "frame_block_zero")
RATIOS = (25, 50, 75)
FIXED = (16, 32, 64)
BRANCH_PAIRS = (RESIDUAL_VARIANTS, PART_VARIANTS)
VARIANTS = ("conv", "mamba", "gru", *RESIDUAL_VARIANTS, *PART_VARIANTS)
PERIOD, GAP = 60, 12
GAUSSIAN_STD = 0.02


def seed_for(*parts):
    key = "/".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def corrupt(x, condition, seed):
    """Simulate observation loss on a clock independent of clip length and validity."""
    if condition == "clean":
        return x
    rng = np.random.default_rng(seed)
    if condition == "gaussian":
        noise = rng.normal(0, GAUSSIAN_STD, (x.shape[1], x.shape[2], x.shape[3], x.shape[0]))
        return x + noise.transpose(3, 0, 1, 2).astype(np.float32) * np.any(x != 0, axis=0)
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    timeline = np.arange(x.shape[1])[:, None, None]
    shape = x.shape[2:] if condition == "joint_block_zero" else (1, 1)
    phase = rng.integers(PERIOD, size=shape)
    return np.where((timeline - phase) % PERIOD < GAP, np.float32(0), x)


class Clips(Dataset):
    def __init__(self, samples, conditions, seed, *, epoch=None, clean_train=False):
        self.samples = samples
        self.conditions = conditions
        self.seed = seed
        self.epoch = epoch
        self.clean_train = clean_train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        x = read_xyz(path)
        if self.epoch is None:
            conditions = self.conditions
            key = seed_for(self.seed, "evaluation", path.stem)
        else:
            key = seed_for(self.seed, "training", path.stem, self.epoch)
            conditions = ("clean",) if self.clean_train else (CONDITIONS[key % len(CONDITIONS)],)
        inputs = [torch.from_numpy(corrupt(x, name, seed_for(key, name))) for name in conditions]
        return inputs, label, x.shape[1]


def collate(items):
    clips, labels, lengths = zip(*items)
    size = max(lengths)
    batches = [torch.stack([F.pad(x, (0, 0, 0, 0, 0, size - x.size(1))) for x in condition])
               for condition in zip(*clips)]
    return batches, torch.tensor(labels), torch.tensor(lengths)


def loader(dataset, args, *, order_seed=None):
    generator = None if order_seed is None else torch.Generator().manual_seed(order_seed)
    return DataLoader(dataset, batch_size=args.batch, num_workers=args.workers, collate_fn=collate,
                      shuffle=generator is not None, generator=generator, pin_memory=args.device == "cuda")


def develop_split(raw, seed, train_per_class, dev_per_class):
    groups = {False: defaultdict(list), True: defaultdict(list)}
    for path, label in split_samples(raw, training=True):
        groups[int(path.stem[9:12]) in DEV_SUBJECTS][label].append((path, label))
    splits = []
    for dev, cap in ((False, train_per_class), (True, dev_per_class)):
        selected = []
        for label in range(60):
            candidates = groups[dev][label]
            if not candidates:
                raise ValueError(f"Missing class {label + 1} in development protocol, dev={dev}")
            rng = random.Random(seed_for(seed, "subset", dev, label))
            selected.extend(rng.sample(candidates, min(cap, len(candidates))) if cap else candidates)
        splits.append(sorted(selected))
    return tuple(splits)


def endpoints(lengths):
    points = {f"observed_{r}pct": (lengths * r + 99) // 100 - 1 for r in RATIOS}
    points.update({f"frame_{f}": torch.full_like(lengths, f - 1) for f in FIXED})
    points["full"] = lengths - 1
    return points


@torch.inference_mode()
def evaluate(model, samples, args, protocol):
    model.eval()
    conditions = protocol["conditions"]
    dataset = Clips(samples, conditions, protocol["seed"])
    predictions = {condition: {name: [] for name in endpoints(torch.ones(1, dtype=torch.long))}
                   for condition in conditions}
    for batches, labels, lengths in loader(dataset, args):
        rows = torch.arange(len(labels), device=args.device)
        lengths = lengths.to(args.device, non_blocking=True)
        points = endpoints(lengths)
        for condition, x in zip(conditions, batches):
            logits = model(x.to(args.device, non_blocking=True))
            for name, index in points.items():
                prediction = logits[rows, torch.minimum(index, lengths - 1)].argmax(-1)
                prediction = prediction.masked_fill(index >= lengths, -1)
                predictions[condition][name].extend(prediction.tolist())
    labels = np.array([label for _, label in samples])
    metrics = {}
    for condition, by_endpoint in predictions.items():
        metrics[condition] = {}
        for name, prediction in by_endpoint.items():
            valid = np.asarray(prediction) >= 0
            total = int(valid.sum())
            correct = int((np.asarray(prediction)[valid] == labels[valid]).sum())
            metrics[condition][name] = dict(correct=correct, total=total,
                                            top1_pct=100 * correct / total if total else None)
    macro = {}
    for name in predictions["clean"]:
        scores = [metrics[condition][name]["top1_pct"] for condition in conditions if condition != "clean"]
        macro[name] = sum(scores) / len(scores) if all(score is not None for score in scores) else None
    return dict(metrics=metrics, corrupted_macro_top1_pct=macro, predictions=predictions)


def train_model(variant, samples, args, protocol):
    # Copy the same initial tensors into every operator's shared backbone.
    torch.manual_seed(protocol["seed"])
    coordinates = protocol.get("coordinates", "legacy")
    reference = OnlineSTGCN("conv", coordinates=coordinates).state_dict()
    model = OnlineSTGCN(variant, coordinates=coordinates)
    shared = {k: v for k, v in reference.items()
              if variant not in ("mamba", "gru") or not k.startswith("blocks.6.temporal.")}
    if variant in (*RESIDUAL_VARIANTS, *PART_VARIANTS):
        control = OnlineSTGCN("conv_residual", coordinates=coordinates).state_dict()
        shared.update({k: v for k, v in control.items()
                       if k.startswith(("blocks.6.branch.embed.", "blocks.6.branch.project."))})
    model.load_state_dict(shared, strict=False)
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=protocol["lr"], weight_decay=0.01)
    for epoch in range(protocol["epochs"]):
        started = time.perf_counter()
        epoch_seed = seed_for(protocol["seed"], "epoch", epoch)
        torch.manual_seed(epoch_seed)
        dataset = Clips(samples, protocol["conditions"], protocol["seed"], epoch=epoch,
                        clean_train=protocol["clean_train"])
        model.train()
        total_loss = torch.zeros((), device=args.device)
        for batches, labels, lengths in loader(dataset, args, order_seed=epoch_seed):
            labels = labels.to(args.device, non_blocking=True)
            lengths = lengths.to(args.device, non_blocking=True)
            x = batches[0].to(args.device, non_blocking=True)
            with torch.autocast(device_type=args.device, dtype=torch.bfloat16, enabled=protocol["bf16"]):
                logits = model(x)
                points = endpoints(lengths)
                indices = torch.stack([points[f"observed_{r}pct"] for r in RATIOS] + [points["full"]], dim=1)
                scores = logits.gather(1, indices[..., None].expand(-1, -1, logits.size(-1)))
                loss = F.cross_entropy(scores.flatten(0, 1), labels.repeat_interleave(indices.size(1)))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.detach() * len(labels)
        mean_loss = total_loss.item() / len(samples)
        print(f"{variant} epoch={epoch + 1} loss={mean_loss:.5f} "
              f"elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return model.eval()


def state_bytes(state):
    storages = {}

    def collect(item):
        if isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(item, (list, tuple)):
            for part in item:
                collect(part)

    collect((state.layers, state.feature_sum, state.last_logits))
    return sum(storages.values())


@torch.inference_mode()
def benchmark(model, device, *, warmup=32, steps=240):
    """Measure synchronized batch-one stream calls with a device-resident pose."""
    model.eval()
    frame = torch.randn((1, 3, 1, 25, 2), generator=torch.Generator().manual_seed(0)).to(device)
    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    if cuda:
        torch.cuda.empty_cache()
    state = None
    for _ in range(warmup):
        _, state = model.stream(frame, state)
    del state
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    floor = torch.cuda.memory_allocated() if cuda else None

    def timed(state):
        sync()
        start = time.perf_counter()
        _, next_state = model.stream(frame, state)
        sync()
        return (time.perf_counter() - start) * 1000, next_state

    first = [timed(None)[0] for _ in range(32)]
    _, state = model.stream(frame)
    elapsed = []
    fresh = []
    for _ in range(steps):
        frame_index = state.frames
        ms, state = timed(state)
        elapsed.append(ms)
        if frame_index % model.output_stride == 0:
            fresh.append(ms)
    branch = model.blocks[6].branch
    return dict(device=torch.cuda.get_device_name() if cuda else "cpu", dtype="float32",
                batch=1, warmup_calls=warmup, update_calls=steps, first_calls=len(first),
                parameters=sum(p.numel() for p in model.parameters()),
                block7_temporal_parameters=sum(p.numel() for p in model.blocks[6].temporal.parameters()),
                block7_branch_parameters=sum(p.numel() for p in branch.parameters()) if branch else 0,
                first_output_frame=1, additional_wait_frames=model.wait_frames,
                new_logits_every_frames=model.output_stride,
                first_ms_mean=float(np.mean(first)), first_ms_p95=float(np.percentile(first, 95)),
                update_ms_mean=float(np.mean(elapsed)), update_ms_p95=float(np.percentile(elapsed, 95)),
                fresh_ms_p95=float(np.percentile(fresh, 95)), state_bytes=state_bytes(state),
                resident_cuda_bytes=floor, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else None)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def revision():
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Commit tracked changes before recording a reproducible run")
    return git("rev-parse", "HEAD")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def records(samples):
    return [(path.stem, label) for path, label in samples]


def match_development(path, protocol, train, dev):
    """Match the reference fit/dev data and training recipe."""
    reference = read_json(path)
    for key in ("seed", "dev_subjects", "conditions", "ratios", "fixed_frames", "period", "gap",
                "gaussian_std_m", "epochs", "batch", "lr", "clean_train", "bf16",
                "torch", "numpy", "training_device", "training_gpu"):
        if reference["protocol"][key] != protocol[key]:
            raise ValueError(f"Development reference differs in {key}")
    for name, samples in (("train", train), ("dev", dev)):
        if reference[name] != [[sample, label] for sample, label in records(samples)]:
            raise ValueError(f"Development reference differs in the {name} sample list")
    return reference["protocol"]


def compare_development(conv, mamba, dev, conditions, *, reference="conv", contender="mamba"):
    labels = np.array([label for _, label in dev])
    points = ("frame_32", "full")
    result = {}
    for point in points:
        metrics = {}
        for condition in conditions:
            a = np.asarray(conv["predictions"][condition][point])
            b = np.asarray(mamba["predictions"][condition][point])
            if a.shape != labels.shape or b.shape != labels.shape or not np.array_equal(a >= 0, b >= 0):
                raise ValueError(f"Development predictions differ in sample alignment for {condition}/{point}")
            valid = a >= 0
            a_correct, b_correct = a[valid] == labels[valid], b[valid] == labels[valid]
            wins = int((~a_correct & b_correct).sum())
            losses = int((a_correct & ~b_correct).sum())
            total = int(valid.sum())
            metrics[condition] = {"total": total, f"{reference}_correct": int(a_correct.sum()),
                                  f"{contender}_correct": int(b_correct.sum()), f"{contender}_only_correct": wins,
                                  f"{reference}_only_correct": losses,
                                  "delta_pp": 100 * (wins - losses) / total if total else None}
        deltas = [metrics[condition]["delta_pp"] for condition in conditions if condition != "clean"]
        result[point] = dict(by_condition=metrics, corrupted_macro_delta_pp=(
            sum(deltas) / len(deltas) if all(delta is not None for delta in deltas) else None))
    return result


@contextmanager
def development_lock(run):
    # The OS releases the lock even when the training process is interrupted.
    with (run / ".develop.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Another process is using development run {run}") from error
        yield


def run_development(args, protocol, train, dev):
    manifest_path = args.run / "protocol.json"
    manifest = dict(protocol=protocol, train=[list(row) for row in records(train)],
                    dev=[list(row) for row in records(dev)])
    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError(f"Saved development protocol or code differs in {args.run}. Use a new --run path.")
    else:
        if any(path.name not in {".develop.lock", "protocol.tmp"} for path in args.run.iterdir()):
            raise ValueError(f"{args.run} contains files without a development manifest. Use a new --run path.")
        write_json(manifest_path, manifest)

    print(f"train={len(train)} dev={len(dev)} variants={args.variants}", flush=True)
    for variant in args.variants:
        checkpoint = args.run / f"{variant}.pt"
        report = args.run / f"{variant}_dev.json"
        if report.exists():
            if not checkpoint.is_file():
                raise ValueError(f"{report} exists without its checkpoint. Use a new --run path.")
            print(f"{variant} development complete, reusing {report}", flush=True)
            continue
        if checkpoint.is_file():
            print(f"{variant} loading checkpoint to complete development evaluation", flush=True)
            model = OnlineSTGCN(variant, coordinates=protocol["coordinates"])
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            model.to(args.device)
        else:
            model = train_model(variant, train, args, protocol)
            temporary = checkpoint.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
        result = evaluate(model, dev, args, protocol)
        result["inference_cost"] = benchmark(model, args.device)
        write_json(report, result)
        print(f"{variant} dev metrics {json.dumps(result['metrics'])}", flush=True)
        del model


def develop(args):
    commit = revision()
    train, dev = develop_split(args.raw, args.seed, args.train_per_class, args.dev_per_class)
    protocol = dict(commit=commit, seed=args.seed, dev_subjects=list(DEV_SUBJECTS), variants=args.variants,
                    coordinates=args.coordinates, conditions=list(CONDITIONS), ratios=list(RATIOS),
                    fixed_frames=list(FIXED), period=PERIOD, gap=GAP,
                    gaussian_std_m=GAUSSIAN_STD, epochs=args.epochs, batch=args.batch, lr=args.lr,
                    clean_train=args.clean_train, bf16=args.bf16, test_ids_sha256=TEST_IDS_SHA256,
                    torch=str(torch.__version__), numpy=np.__version__, training_device=args.device,
                    training_gpu=torch.cuda.get_device_name() if args.device == "cuda" else None)
    conv_report = None
    branch_pair = next((pair for pair in BRANCH_PAIRS if set(args.variants) == set(pair)), None)
    if branch_pair:
        protocol["residual_scale"] = RESIDUAL_SCALE
    if args.match_development:
        reference = match_development(args.match_development, protocol, train, dev)
        protocol["reference_manifest_sha256"] = sha256(args.match_development)
        if args.variants == ["mamba"] or branch_pair:
            if "conv" not in reference["variants"] or reference.get("coordinates", "legacy") != args.coordinates:
                raise ValueError("This development run requires a convolutional reference with the same coordinates")
            files = [args.match_development.parent / name for name in ("conv.pt", "conv_dev.json")]
            if not all(path.is_file() for path in files):
                raise ValueError("The convolutional reference needs both conv.pt and conv_dev.json")
            protocol["conv_reference_sha256"] = {path.name: sha256(path) for path in files}
            conv_report = read_json(files[1])
    try:
        args.run.mkdir(parents=True, exist_ok=args.resume)
    except FileExistsError:
        raise ValueError(f"{args.run} already exists. Use --resume with the same code and settings, "
                         "or choose a new --run path.") from None
    with development_lock(args.run):
        run_development(args, protocol, train, dev)
        if branch_pair:
            reports = {"conv": conv_report, **{v: read_json(args.run / f"{v}_dev.json") for v in branch_pair}}
            pairs = (("conv", branch_pair[0]), ("conv", branch_pair[1]), branch_pair)
            comparisons = {f"{b}_vs_{a}": compare_development(
                reports[a], reports[b], dev, CONDITIONS, reference=a, contender=b) for a, b in pairs}
            write_json(args.run / "paired_dev.json", dict(comparisons=comparisons,
                       inference_cost={v: report["inference_cost"] for v, report in reports.items()}))
            print(f"paired dev {json.dumps(comparisons)}", flush=True)
        elif conv_report is not None:
            mamba_report = read_json(args.run / "mamba_dev.json")
            comparison = compare_development(conv_report, mamba_report, dev, CONDITIONS)
            write_json(args.run / "paired_dev.json", dict(endpoints=comparison,
                       inference_cost={"conv": conv_report["inference_cost"],
                                       "mamba": mamba_report["inference_cost"]}))
            print(f"paired dev {json.dumps(comparison)}", flush=True)


def lock_or_test(args):
    manifest_path = args.run / "protocol.json"
    manifest = read_json(manifest_path)
    protocol = manifest["protocol"]
    if not {"conv", "mamba"} <= set(protocol["variants"]):
        raise ValueError("A single-model development run cannot be locked or tested")
    if protocol["commit"] != revision():
        raise ValueError("Use the exact committed code from development")
    files = [manifest_path]
    for variant in protocol["variants"]:
        files.extend([args.run / f"{variant}.pt", args.run / f"{variant}_dev.json"])
    current = {file.name: sha256(file) for file in files}
    lock = args.run / "locked.json"
    if args.stage == "lock":
        with lock.open("x", encoding="utf-8") as stream:
            json.dump(current, stream, indent=2)
        print(f"Locked {lock}", flush=True)
        return
    if read_json(lock) != current:
        raise ValueError("Locked protocol, checkpoint or development report changed")
    samples = test_split(args.raw)
    out = args.run / "xsub_test"
    out.mkdir(exist_ok=True)
    metadata = out / "evaluation.json"
    evaluation = dict(lock=current, batch=args.batch, device=args.device,
                      gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                      torch=str(torch.__version__), numpy=np.__version__)
    if metadata.exists():
        if read_json(metadata) != evaluation:
            raise ValueError("Use the original test device, batch size and library versions to resume")
    else:
        write_json(metadata, evaluation)
    write_json(out / "samples.json", records(samples))
    for variant in protocol["variants"]:
        destination = out / f"{variant}.json"
        if destination.exists():
            continue
        model = OnlineSTGCN(variant, coordinates=protocol.get("coordinates", "legacy"))
        model.load_state_dict(torch.load(args.run / f"{variant}.pt", map_location="cpu", weights_only=True))
        result = evaluate(model.to(args.device), samples, args, protocol)
        write_json(destination, result)
        print(f"{variant} test metrics {json.dumps(result['metrics'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("develop", "lock", "test"):
        stage = stages.add_parser(name)
        stage.add_argument("--run", type=Path, default=ROOT / "work_dir/online_stgcn_mamba/dev_2026")
        if name != "lock":
            stage.add_argument("--raw", type=Path, default=RAW)
            stage.add_argument("--batch", type=int, default=4)
            stage.add_argument("--workers", type=int, default=4)
            stage.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    dev = stages.choices["develop"]
    dev.add_argument("--variants", nargs="+", choices=VARIANTS, default=["conv", "mamba"])
    dev.add_argument("--seed", type=int, default=2026)
    dev.add_argument("--epochs", type=int, default=6)
    dev.add_argument("--train-per-class", type=int, default=80, help="0 uses every training sample")
    dev.add_argument("--dev-per-class", type=int, default=20, help="0 uses every development sample")
    dev.add_argument("--lr", type=float, default=0.001)
    dev.add_argument("--clean-train", action="store_true")
    dev.add_argument("--bf16", action="store_true")
    dev.add_argument("--coordinates", choices=("legacy", "centered"), default="legacy")
    dev.add_argument("--match-development", type=Path, help="Require the saved split and training recipe")
    dev.add_argument("--resume", action="store_true", help="Reuse a matching development run or create it")
    args = parser.parse_args()
    if args.stage != "lock":
        if args.batch < 1 or args.workers < 0:
            parser.error("Expected positive batch size and nonnegative workers")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA requested but unavailable")
    if args.stage == "develop":
        if args.epochs < 1 or min(args.train_per_class, args.dev_per_class) < 0 or args.lr <= 0:
            parser.error("Expected positive epochs and learning rate, and nonnegative split caps")
        variants = set(args.variants)
        branches = tuple(set(pair) for pair in BRANCH_PAIRS)
        allowed = ({"conv"}, {"mamba"}, {"conv", "mamba"}, {"conv", "mamba", "gru"}, *branches)
        if len(variants) != len(args.variants) or variants not in allowed:
            parser.error("Use conv, mamba, conv+mamba (optional gru), or both variants of a branch pair")
        if (variants == {"mamba"} or variants in branches) and not args.match_development:
            parser.error("This development run requires --match-development pointing to the convolutional reference")
        if args.bf16 and (args.device != "cuda" or not torch.cuda.is_bf16_supported()):
            parser.error("--bf16 requires a CUDA GPU with bfloat16 support")
        try:
            develop(args)
        except ValueError as error:
            parser.error(str(error))
    else:
        lock_or_test(args)


if __name__ == "__main__":
    main()
