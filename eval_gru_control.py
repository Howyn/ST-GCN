"""Train a parameter-matched GRU replacement for the original module A."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from calibrate_refiner import load_run
from eval_bilateral import check_screen
from eval_refiner import write_json
from net.pose_refiner import PoseRefiner
from net.temporal_bilateral import bilateral_tracks
from ntu60_eval import RAW, ROOT, SHA256, TEST_IDS_SHA256, WEIGHTS, load_model, test_split
from probe_data import CONDITIONS
from probe_refiner import TRACKS, WINDOW, TrainingWindows, apply_correction, collect, fit
from probe_sg import BILATERAL_SPEC
from supplement import digest, main_predictions, read
from supplement_stats import paired_bootstrap, scores
from supplement_views import STANDARD, Inference


CONTROL_METHODS = ("gru", "gru_b")
PAIRS = (("a", "gru"), ("ab", "gru_b"))


class GRUMixer(nn.Module):
    """Causal mixer with the same input/output width as the original Mamba block."""
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(32, 21, batch_first=True)
        self.output = nn.Linear(21, 32)

    def forward(self, embedded):
        states, _ = self.recurrent(embedded)
        return self.output(states)


def gru_refiner():
    # PoseRefiner applies the same mixer to the forward and reverse tracks.
    return PoseRefiner(mixer_factory=GRUMixer)


class GRUInference(Inference):
    def forward(self, x, names, fixed):
        refined = apply_correction(x, self.nets["gru"].refine(x), self.args.alpha)
        result = {}
        for name in names:
            if name == "gru":
                view = refined
            elif name == "gru_b":
                view = bilateral_tracks(refined)
            else:
                raise ValueError(f"Unknown variant: {name}")
            logits = self.model(view)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite {name} logits")
            result[name] = logits.argmax(1).cpu()
        return result


def summarize(rows, labels, ids, *, repeats=10000):
    accuracy = scores(rows, labels)
    for row in accuracy.values():
        row["three_conditions_includes_frame_boundary"] = row.pop("mean_corrupted")
    correct = {name: pred == labels[:, None] for name, pred in rows.items()}
    paired = {}
    for left, right in PAIRS:
        gain = (correct[left] & ~correct[right]).sum(0)
        loss = (correct[right] & ~correct[left]).sum(0)
        paired[f"{left}_minus_{right}"] = {
            c: dict(left_only_correct=int(g), right_only_correct=int(l), delta_pp=100*int(g-l)/len(labels))
            for c, g, l in zip(CONDITIONS, gain, loss)
        }
    intervals = paired_bootstrap(rows, labels, ids, repeats=repeats, pairs=PAIRS)
    for conditions in intervals["comparisons"].values():
        conditions["three_conditions_includes_frame_boundary"] = conditions.pop("mean_corrupted")
    return dict(top1_pct=accuracy, paired=paired, bootstrap=intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026")
    parser.add_argument("--out", type=Path, default=ROOT/"work_dir/gru_control_2026")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if args.out.resolve() == args.run.resolve():
        parser.error("Select a separate output directory.")
    args.device = "cuda"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    report, _, nets = load_run(args)
    bilateral = args.run/"bilateral_dev.json"
    args.alpha = check_screen(report, read(args.run/"calibration.json"), read(bilateral))
    params_a = sum(p.numel() for p in nets["mamba"].parameters())
    del nets
    samples = test_split(args.raw)
    labels = np.asarray([label for _, label in samples])
    ids = [path.stem for path, _ in samples]
    settings = dict(seed=args.seed, alpha=args.alpha, stgcn=SHA256,
                    refiners={name: digest(args.run/f"{name}.pt") for name in ("mamba", "reset")},
                    split=TEST_IDS_SHA256, protocols=report["protocols"], conditions=list(CONDITIONS),
                    torch=str(torch.__version__), numpy=np.__version__, device=args.device)
    saved = main_predictions(args, samples, settings, digest(bilateral))
    fit_samples = [(args.raw/(name+".skeleton"), int(name[-3:])-1) for name, _ in report["fit"]]
    manifest = dict(
        schema=1, settings=settings, epochs=report["epochs"], fit=report["fit"], test_n=len(samples),
        window=WINDOW, tracks=TRACKS, gpu=torch.cuda.get_device_name(), bilateral=BILATERAL_SPEC,
        gru=dict(hidden=21, projection_out=32, shared_direction_weights=True),
        sources={key: digest(args.run/key) for key in
                 ("results.json", "calibration.json", "bilateral_dev.json", "xsub_test.json", "bilateral_xsub.json")})
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/"manifest.json"
    checkpoint = args.out/"gru.pt"
    if path.exists():
        if read(path) != manifest:
            parser.error("Existing run uses different settings. Choose a new --out.")
    else:
        if checkpoint.exists():
            parser.error("Checkpoint exists without a manifest.")
        write_json(path, manifest)

    if not checkpoint.exists():
        stage = args.out/"training"
        stage.mkdir(exist_ok=True)
        fit_args = SimpleNamespace(seed=args.seed, device=args.device, output=stage)
        cache = collect(TrainingWindows(fit_samples, args.seed, report["epochs"]), args.workers)
        fit(cache, "gru", fit_args, report["epochs"], make_refiner=gru_refiner)
        del cache
        (stage/"gru.pt").replace(checkpoint)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["variant"], state["seed"], state["epochs"]) != ("gru", args.seed, report["epochs"]):
        raise ValueError("GRU checkpoint does not match the locked run")
    gru = gru_refiner()
    gru.load_state_dict(state["refiner"], strict=True)
    gru = gru.cuda().eval()
    params_gru = sum(p.numel() for p in gru.parameters())
    checkpoint_hash = digest(checkpoint)
    fingerprint = hashlib.sha256(path.read_bytes()+checkpoint_hash.encode()).hexdigest()
    engine = GRUInference(load_model(args.weights).cuda().requires_grad_(False),
                          {"gru": gru}, args, fingerprint)
    predicted = engine.run("gru_xsub", samples, STANDARD, CONTROL_METHODS)
    rows = {**{key: saved[key] for key in ("frozen", "a", "ab")}, **predicted}
    result = dict(meta=manifest, params=dict(mamba=params_a, gru=params_gru),
                  gru_checkpoint_sha256=checkpoint_hash, **summarize(rows, labels, ids),
                  main_conditions=["gaussian", "joint_block20"], boundary="frame_block20",
                  scope="Existing X-Sub, one training seed, whole mixer replacement, common fixed alpha.")
    output = args.out/"xsub_gru_control.json"
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
