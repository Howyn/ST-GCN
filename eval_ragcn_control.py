"""Compare the public ICIP 2019 two-stream RA-GCN with the frozen ST-GCN systems."""
import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from eval_bilateral import validate_rows
from eval_native_tracking import group_summary
from eval_refiner import write_json
from ntu60_eval import RAW, ROOT, SHA256, TEST_IDS_SHA256, perturb_spec, read_xyz, test_split
from probe_data import CONDITIONS
from probe_sg import BILATERAL_SPEC
from supplement import digest, read
from supplement_views import Inference, view


UPSTREAM_COMMIT = "aa9fcbafcacbb71972ef9c84f9437659a746e8ba"
CHECKPOINT = "1002_2s_RA-GCN_NTUcs.pth.tar"
EVAL_CONDITIONS = ("clean", "gaussian", "joint_block20")
SPECS = [view(name) for name in EVAL_CONDITIONS]
CLEAN_REFERENCE = 85.8
CLEAN_TOLERANCE_PP = 0.5


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_ragcn(upstream, weights):
    nets = load_module("ragcnv1_nets", upstream / "src/nets.py")
    graph = load_module("ragcnv1_graph", upstream / "src/graph.py")
    adjacency = torch.as_tensor(graph.Graph(max_hop=2).A, dtype=torch.float32)
    model = nets.RA_GCN((9, 300, 25, 2), 60, adjacency, 0.5, (5, 2), 2, "cs", False)
    checkpoint = torch.load(weights, weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval().requires_grad_(False)


class RawViews(Dataset):
    def __init__(self, samples, specs):
        self.samples = samples
        self.specs = specs

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, _ = self.samples[index]
        # The original RA-GCN loader parses the clean coordinates in double precision.
        # For noisy views, round to the shared float32 coordinates before applying perturb_spec.
        clean = read_xyz(path, dtype=np.float64)
        data = np.zeros((len(self.specs), 3, 300, 25, 2), dtype=np.float64)
        for i, item in enumerate(self.specs):
            spec = item["protocol"]
            coordinates = clean if spec["kind"] == "clean" else perturb_spec(
                clean.astype(np.float32), path.stem, spec, item["seed"])
            data[i, :, :clean.shape[1]] = coordinates
        return data


def official_features(x):
    # The three channel blocks of the author's Data_transform, after padding.
    displacement = torch.zeros_like(x)
    displacement[:, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
    relative = x - x[:, :, :, 1:2]
    return torch.cat((x, displacement, relative), dim=1).float()


class RAGCNInference(Inference):
    def loader(self, samples, specs):
        return DataLoader(RawViews(samples, specs), batch_size=4, num_workers=self.args.workers,
                          pin_memory=self.args.device == "cuda")

    def forward(self, x, names, fixed):
        logits, _ = self.model(official_features(x))
        if not torch.isfinite(logits).all():
            raise ValueError("RA-GCN produced non-finite scores.")
        return {"ragcn": logits.argmax(1).cpu()}


def existing_predictions(path, ids, labels):
    report = read(path)
    if report["ids"] != ids or report["labels"] != labels.tolist() or report["done"] != len(ids):
        raise ValueError("Existing results do not match the ordered X-Sub samples.")
    expected = dict(seed=2026, alpha=0.5, stgcn=SHA256, split=TEST_IDS_SHA256,
                    conditions=list(CONDITIONS), filter=BILATERAL_SPEC)
    if any(report["manifest"][key] != value for key, value in expected.items()):
        raise ValueError("Existing ST-GCN results use a different configuration.")
    if any(report["manifest"]["protocols"][v["condition"]] != v["protocol"] for v in SPECS):
        raise ValueError("Existing ST-GCN results use different perturbations.")
    rows = {}
    columns = [CONDITIONS.index(name) for name in EVAL_CONDITIONS]
    for method in ("frozen", "ab"):
        predictions = report["predictions"][method]
        validate_rows(predictions, len(ids), method)
        rows[method] = np.asarray(predictions)[:, columns]
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("/root/autodl-tmp") / CHECKPOINT)
    parser.add_argument("--original", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026/bilateral_xsub.json")
    parser.add_argument("--out", type=Path, default=ROOT/"work_dir/ragcn_control_2026")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    args.device = "cuda"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    repo = args.upstream.resolve()
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError(f"Expected RA-GCNv1 source commit {UPSTREAM_COMMIT}, got {revision}")
    changed = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--",
                                      "src", "configs/1002.yaml", "datasets/cs_eval.txt"], text=True)
    if changed:
        raise ValueError("Relevant RA-GCNv1 source files differ from the pinned checkout.")
    samples = test_split(args.raw)
    ids = [p.stem for p, _ in samples]
    labels = np.asarray([y for _, y in samples])
    official = [Path(row.strip()).stem for row in (repo/"datasets/cs_eval.txt").read_text().splitlines()
                if row.strip()]
    if sorted(official) != ids:
        raise ValueError("The author's full X-Sub evaluation list does not match the shared samples.")

    rows = existing_predictions(args.original, ids, labels)
    meta = dict(test_n=len(ids), test_subjects=len({stem[9:12] for stem in ids}), seed=2026,
                upstream_commit=revision, checkpoint_sha256=digest(args.weights),
                original_sha256=digest(args.original), split_sha256=TEST_IDS_SHA256,
                official_clean_reference_pct=CLEAN_REFERENCE, clean_tolerance_pp=CLEAN_TOLERANCE_PP,
                runtime=dict(torch=str(torch.__version__), numpy=np.__version__, gpu=torch.cuda.get_device_name()),
                conditions=SPECS, input="Identical raw-coordinate corruption prior to each model's own preprocessing")
    fingerprint = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    model = load_ragcn(repo, args.weights).cuda()
    engine = RAGCNInference(model, {}, args, fingerprint)
    clean = engine.run("official_clean", samples, SPECS[:1], ("ragcn",))["ragcn"]
    clean_pct = float(100 * (clean[:, 0] == labels).mean())
    print(f"RA-GCNv1 clean replay: {clean_pct:.2f}% (paper {CLEAN_REFERENCE:.1f}%)", flush=True)
    if abs(clean_pct - CLEAN_REFERENCE) > CLEAN_TOLERANCE_PP:
        raise ValueError("Clean replay differs by more than 0.5 pp. Perturbed evaluation was not run.")
    perturbed = engine.run("shared_perturbations", samples, SPECS[1:], ("ragcn",))["ragcn"]
    rows["ragcn"] = np.concatenate((clean, perturbed), axis=1)
    accuracy = {method: dict(zip(EVAL_CONDITIONS, (100 * (pred == labels[:, None]).mean(0)).tolist()))
                for method, pred in rows.items()}
    all_samples = np.ones(len(labels), dtype=bool)
    comparisons = {condition: group_summary({"frozen": rows["ragcn"][:, i], "ab": rows["ab"][:, i]},
                                             labels, ids, all_samples)
                   for i, condition in enumerate(EVAL_CONDITIONS)}
    comparison = {condition: {**item["ab_minus_frozen"], "subject_ci95_pp": item["subject_ci95_pp"]}
                  for condition, item in comparisons.items()}
    result = dict(meta=meta, top1_pct=accuracy, ab_minus_ragcn=comparison,
                  scope="Public model-level comparison on shared evaluation inputs; training differs by system.")
    output = args.out/"result.json"
    if output.exists() and read(output) != result:
        raise ValueError("Existing result differs. Use a separate output directory.")
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
