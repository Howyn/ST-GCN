"""Evaluate observable local-zero preprocessing before the existing ST-GCN refiner."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from calibrate_refiner import load_run
from diagnose_joint_fill import normalize_local_zeros, paired
from eval_refiner import check_calibration, write_json
from ntu60_eval import RAW, ROOT, SHA256, TEST_IDS_SHA256, WEIGHTS, load_model, test_split
from supplement_views import Inference, Views, view


SPECS = [view("clean"), view("joint_block20", fill="zero")]


class LocalZeroViews(Views):
    def __getitem__(self, index):
        raw = super().__getitem__(index)
        # Person slots with no observed joints remain zero, including padded frames.
        prepared = np.stack([normalize_local_zeros(clip)[0] for clip in raw])
        return np.concatenate((raw, prepared), axis=1)


class LocalZeroInference(Inference):
    def loader(self, samples, specs):
        return DataLoader(LocalZeroViews(samples, specs), batch_size=4,
                          num_workers=self.args.workers, pin_memory=self.args.device == "cuda")

    def forward(self, x, names, fixed):
        raw, prepared = x.split(3, dim=1)
        original = super().forward(raw.contiguous(), ("frozen",), {})
        processed = super().forward(prepared.contiguous(), ("frozen", "a"), {})
        return dict(stgcn=original["frozen"], local_mean_stgcn=processed["frozen"],
                    local_mean_a_stgcn=processed["a"])


def report_conditions(rows, labels):
    results = {}
    for i, condition in enumerate(("clean", "joint_zero20")):
        predictions = {method: scores[:, i] for method, scores in rows.items()}
        raw = predictions["stgcn"]
        prepared = predictions["local_mean_stgcn"]
        repaired = predictions["local_mean_a_stgcn"]
        results[condition] = dict(
            top1_pct={name: 100*int((pred == labels).sum())/len(labels)
                      for name, pred in predictions.items()},
            preprocessing_minus_stgcn=paired(prepared, raw, labels),
            a_minus_same_preprocessing=paired(repaired, prepared, labels),
            pipeline_minus_stgcn=paired(repaired, raw, labels))
    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026")
    parser.add_argument("--out", type=Path, default=ROOT/"work_dir/local_zero_refiner_2026")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if args.out.resolve() == args.run.resolve():
        parser.error("Use a separate output directory.")
    args.device = "cuda"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    report, _, nets = load_run(args)
    calibration = json.loads((args.run/"calibration.json").read_bytes())
    alpha = check_calibration(report, calibration)
    samples = test_split(args.raw)
    labels = np.asarray([label for _, label in samples])
    meta = dict(n=len(samples), seed=args.seed, alpha=alpha, split_sha256=TEST_IDS_SHA256,
                backbone_sha256=SHA256, preprocessing="observable same-frame same-person visible mean",
                mamba_sha256=hashlib.sha256((args.run/"mamba.pt").read_bytes()).hexdigest(),
                torch=str(torch.__version__), numpy=np.__version__, device=torch.cuda.get_device_name(),
                specs=SPECS)
    fingerprint = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    path = args.out/"result.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["meta"] != meta:
            parser.error("Existing result has a different configuration. Use a separate --out.")
        print(json.dumps(saved, indent=2), flush=True)
        return
    model = load_model(args.weights).cuda().requires_grad_(False)
    engine = LocalZeroInference(model, nets, args, fingerprint)
    rows = engine.run("xsub", samples, SPECS, ("stgcn", "local_mean_stgcn", "local_mean_a_stgcn"))
    results = dict(meta=meta, conditions=report_conditions(rows, labels))
    write_json(path, results)
    print(json.dumps(results, indent=2), flush=True)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
