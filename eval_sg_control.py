"""Evaluate the previously screened SG(5,2) filter on the frozen NTU60 X-Sub protocol."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from calibrate_refiner import load_run
from eval_bilateral import check_screen, validate_rows
from eval_refiner import write_json
from net.sg_filter import smooth_tracks
from ntu60_eval import RAW, ROOT, SHA256, TEST_IDS_SHA256, WEIGHTS, load_model, test_split
from probe_data import CONDITIONS
from probe_sg import BILATERAL_SPEC
from supplement import digest, main_predictions, read
from supplement_stats import METHODS, scores
from supplement_views import STANDARD, Inference


SG_SPEC = "SG(5,2) after repair, valid windows only"
SG_METHODS = ("sg", "a_sg")


class SGInference(Inference):
    def forward(self, x, names, fixed):
        inputs = {"sg": x, "a_sg": self.repair(x)}
        result = {}
        for name in names:
            logits = self.model(smooth_tracks(inputs[name]))
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite {name} logits")
            result[name] = logits.argmax(1).cpu()
        return result


def comparisons(rows, labels):
    hits = {m: np.asarray(pred) == labels[:, None] for m, pred in rows.items()}
    pairs = (("b", "sg"), ("ab", "a_sg"), ("sg", "frozen"), ("a_sg", "a"))
    details = {}
    for left, right in pairs:
        gain = (hits[left] & ~hits[right]).sum(0)
        loss = (hits[right] & ~hits[left]).sum(0)
        by_condition = {
            condition: dict(left_only_correct=int(g), right_only_correct=int(l),
                            delta_pp=100*int(g-l)/len(labels))
            for condition, g, l in zip(CONDITIONS, gain, loss)
        }
        by_condition["mean_corrupted_includes_frame_boundary_pp"] = float(
            100*(gain[1:]-loss[1:]).sum()/(3*len(labels)))
        details[f"{left}_minus_{right}"] = by_condition
    return details


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026")
    parser.add_argument("--out", type=Path, default=ROOT/"work_dir/refiner_sg_control_2026")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if args.out.resolve() == args.run.resolve():
        parser.error("Select a separate output directory.")
    args.device = "cuda"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    report, dev, nets = load_run(args)
    bilateral_path = args.run/"bilateral_dev.json"
    bilateral_screen = read(bilateral_path)
    alpha = check_screen(report, read(args.run/"calibration.json"), bilateral_screen)
    samples = test_split(args.raw)
    labels = np.asarray([label for _, label in samples])
    settings = dict(seed=args.seed, alpha=alpha, stgcn=SHA256,
                    refiners={name: digest(args.run/f"{name}.pt") for name in ("mamba", "reset")},
                    split=TEST_IDS_SHA256, protocols=report["protocols"], conditions=list(CONDITIONS),
                    torch=str(torch.__version__), numpy=np.__version__, device=args.device)
    saved = main_predictions(args, samples, settings, digest(bilateral_path))
    sg_path = args.run/"sg5_dev.json"
    sources = {name: digest(args.run/name)
               for name in ("bilateral_dev.json", "bilateral_xsub.json", "xsub_test.json")}
    if sg_path.exists():
        sg_screen = read(sg_path)
        for key, expected in dict(seed=args.seed, alpha=alpha, filter=SG_SPEC, ids=report["dev"],
                                  labels=report["labels"], protocols=report["protocols"],
                                  conditions=list(CONDITIONS), weights=SHA256).items():
            if sg_screen[key] != expected:
                raise ValueError(f"Saved SG development protocol mismatch: {key}")
        for key in ("b", "ab"):
            validate_rows(sg_screen["predictions"][key], len(dev), key)
        sources["sg5_dev.json"] = digest(sg_path)
    else:
        sg_screen = None
        print("Saved SG development file unavailable. Using the fixed SG(5,2) protocol.", flush=True)

    meta = dict(**settings, schema=1, test_n=len(samples), sg=SG_SPEC, bilateral=BILATERAL_SPEC,
                sources=sources, gpu=torch.cuda.get_device_name())
    fingerprint = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    del nets["reset"]
    engine = SGInference(load_model(args.weights).cuda().requires_grad_(False), nets, args, fingerprint)
    if sg_screen is not None:
        examples = dev[:4]
        sample = next(iter(engine.loader(examples, STANDARD))).flatten(0, 1).cuda()
        predicted = engine.forward(sample, SG_METHODS, {})
        for method, key in zip(SG_METHODS, ("b", "ab")):
            if predicted[method].view(len(examples), len(CONDITIONS)).tolist() != sg_screen["predictions"][key][:4]:
                raise ValueError(f"Saved SG development replay mismatch: {method}")
        print("Saved SG development replay verified.", flush=True)

    preds = engine.run("sg_xsub", samples, STANDARD, SG_METHODS)
    rows = {**{name: saved[name] for name in METHODS}, **preds}
    accuracy = scores(rows, labels)
    for row in accuracy.values():
        row["mean_corrupted_includes_frame_boundary"] = row.pop("mean_corrupted")
    result = dict(meta=meta, top1_pct=accuracy, paired=comparisons(rows, labels),
                  main_conditions=["gaussian", "joint_block20"], boundary="frame_block20")
    output = args.out/"xsub_sg_control.json"
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
