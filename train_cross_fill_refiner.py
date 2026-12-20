"""Train the existing Mamba refiner on multiple joint filling conventions."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from calibrate_refiner import load_run
from eval_local_zero_refiner import LocalZeroInference
from eval_refiner import check_calibration, write_json
from net.pose_refiner import PoseRefiner
from ntu60_eval import PROTOCOLS, RAW, ROOT, SHA256, WEIGHTS, load_model, perturb_spec
from probe_data import CONDITIONS
from probe_refiner import TrainingWindows, collect, fit
from diagnose_joint_fill import normalize_local_zeros, paired
from supplement_views import view


JOINT = "joint_block20"
FILLS = ("visible_mean", "joint_previous", "zero")
SPECS = [view("clean"), view("gaussian"), view(JOINT), view(JOINT, fill="joint_previous"),
         view(JOINT, fill="zero"), view("frame_block20")]
NAMES = ("clean", "gaussian", "joint_mean", "joint_previous", "joint_zero", "frame")
METHODS = ("stgcn", "local_mean_stgcn", "local_mean_a_stgcn")


class MixedFillWindows(TrainingWindows):
    def training_input(self, raw, name, index):
        if CONDITIONS[index % len(CONDITIONS)] == JOINT:
            joint_index = index // len(CONDITIONS)
            protocol = dict(PROTOCOLS[JOINT], fill=FILLS[joint_index % len(FILLS)])
            corrupted = perturb_spec(raw, name, protocol, self.seed)
        else:
            corrupted = super().training_input(raw, name, index)
        # TrainingWindows builds supervision from raw and the prepared inputs.
        # This includes observable zero gaps that now have an initial coordinate.
        return normalize_local_zeros(corrupted)[0]


def evaluate_dev(net, dev, args, fingerprint):
    model = load_model(args.weights).cuda().requires_grad_(False)
    engine = LocalZeroInference(model, {"mamba": net}, args, fingerprint)
    rows = engine.run("development", dev, SPECS, METHODS)
    labels = np.asarray([label for _, label in dev])
    results = {}
    for i, name in enumerate(NAMES):
        raw, prepared, refined = (rows[method][:, i] for method in METHODS)
        results[name] = dict(
            top1_pct={method: 100*int((rows[method][:, i] == labels).sum())/len(labels)
                      for method in METHODS},
            a_minus_same_preprocessing=paired(refined, prepared, labels),
            pipeline_minus_stgcn=paired(refined, raw, labels))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026")
    parser.add_argument("--output", type=Path, default=ROOT/"work_dir/cross_fill_refiner_2026")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if args.output.resolve() == args.run.resolve():
        parser.error("Select a separate output directory for the new checkpoint.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.device = "cuda"
    # Validate and reuse the original fit/dev manifests, including the original alpha.
    report, dev, _ = load_run(args)
    alpha = check_calibration(report, json.loads((args.run/"calibration.json").read_bytes()))
    epochs = report["epochs"]
    samples = [(args.raw/(name+".skeleton"), int(name[-3:])-1) for name, _ in report["fit"]]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(seed=args.seed, epochs=epochs, alpha=alpha, training_fills=list(FILLS),
                    weights=SHA256, torch=str(torch.__version__), numpy=np.__version__,
                    fit=report["fit"], dev=report["dev"], eval_specs=SPECS)
    manifest_path = args.output/"manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_bytes()) != manifest:
            parser.error("Existing checkpoint uses different settings. Choose a new --output.")
    else:
        if (args.output/"mamba.pt").exists():
            parser.error("Output contains a checkpoint without a manifest.")
        write_json(manifest_path, manifest)

    checkpoint = args.output/"mamba.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net = PoseRefiner().cuda().eval()
        net.load_state_dict(state["refiner"], strict=True)
        print(f"Reusing {checkpoint}", flush=True)
    else:
        staging = args.output/"training"
        staging.mkdir(exist_ok=True)
        train_args = SimpleNamespace(seed=args.seed, device=args.device, output=staging)
        windows = MixedFillWindows(samples, args.seed, epochs)
        cache = collect(windows, args.workers)
        net = fit(cache, "mamba", train_args, epochs)
        del cache
        (staging/"mamba.pt").replace(checkpoint)

    args.out = args.output
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(manifest_path.read_bytes() + checkpoint_hash.encode()).hexdigest()
    results = evaluate_dev(net, dev, args, fingerprint)
    path = args.output/"development.json"
    report = dict(n=len(dev), seed=args.seed, epochs=epochs, alpha=alpha,
                  checkpoint_sha256=checkpoint_hash, conditions=results)
    write_json(path, report)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
