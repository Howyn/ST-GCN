"""Run only E6-E13 for the frozen NTU60 X-Sub models. No training or main-result writes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from calibrate_refiner import load_run
from eval_bilateral import cached_predictions, check_screen, test_summary, validate_rows
from eval_refiner import write_json
from ntu60_eval import RAW, ROOT, SHA256, TEST_IDS_SHA256, WEIGHTS, load_model, test_split
from probe_data import CONDITIONS
from probe_sg import BILATERAL_SPEC
from supplement_cost import benchmark
from supplement_stats import (METHODS, class_stats, difference, paired_bootstrap, scores, seed_stats)
from supplement_views import (FILLS, OTHER_LEVELS, OTHER_SEEDS, STANDARD, STRENGTHS,
                              Inference, choose_bandwidth)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main_predictions(args, samples, settings, screen_hash):
    path = args.run / "xsub_test.json"
    prev = read(path)
    cached = cached_predictions(prev, samples, settings)
    source = args.run / "bilateral_xsub.json"
    full = read(source)
    expected = dict(settings, filter=BILATERAL_SPEC, screen_sha256=screen_hash)
    for key, value in expected.items():
        if full["manifest"][key] != value:
            raise ValueError(f"Full manifest mismatch: {key}")
    if full["manifest"]["previous_sha256"] not in (None, digest(path)):
        raise ValueError("Wrong xsub_test.json")
    if (full["done"] != len(samples) or full["ids"] != prev["ids"]
            or full["labels"] != prev["labels"]):
        raise ValueError("Test IDs or label mismatch")
    rows = full["predictions"]
    for m in METHODS:
        validate_rows(rows[m], len(samples), m)
    if any(rows[m] != cached[m].tolist() for m in cached):
        raise ValueError("Frozen or A predictions differ across main runs")
    if any(full["summary"][k] != v for k, v in test_summary(rows, full["labels"]).items()):
        raise ValueError("Full test predictions inconsistent with summary")
    return {k: np.asarray(v) for k, v in dict(rows, reset=prev["predictions"]["reset"]).items()}


def fixed_control(engine, dev, screen, samples, main, labels):
    median, slots = engine.dev_scale(dev)
    multipliers = (1, 2, 3, 5)
    fixed = {f"af{k}": k*median for k in multipliers}
    clean = engine.run("e8_dev_clean", dev, STANDARD[:1], list(fixed), fixed)
    dev_labels = np.asarray(screen["labels"])
    counts = {m: int((np.asarray(p)[:, 0] == dev_labels).sum())
              for m, p in {**clean, **screen["predictions"]}.items()}
    chosen = choose_bandwidth({k: counts[f"af{k}"] for k in multipliers}, counts["frozen"], len(dev))
    # Record all four development conditions only after locking the multiplier.
    other = engine.run("e8_dev_corrupted", dev, STANDARD[1:], list(fixed), fixed)
    dev_rows = {m: np.column_stack((clean[m], other[m])) for m in fixed}
    dev_rows.update(screen["predictions"])
    result = dict(dev_n=len(dev), dev_subjects=[13, 28], dev_valid_slots=slots,
                  scale_source="global median over clean development A outputs, per occupied slot "
                               "with a valid triple; single constant in metres for all test clips",
                  global_s_m=median, candidate_sigma_m=fixed, clean_correct=counts,
                  minimum_clean_correct=counts["frozen"] - len(dev)//100,
                  rule="largest multiplier with clean loss vs frozen <=1 pp; no corrupted score used",
                  dev_pct=scores(dev_rows, dev_labels), chosen_multiplier=chosen)
    if chosen is None:
        result["status"] = "no eligible candidate under original clean criterion; no fixed test run"
        return result
    sigma = fixed[f"af{chosen}"]
    result["fixed_sigma_m"] = sigma
    print("E8 locked from clean dev:", counts, "fixed sigma (m)", sigma, flush=True)
    # Fixed and adaptive B share the exact same A checkpoint and alpha.
    test = engine.run("e8_fixed", samples, STANDARD, ["af_fixed"], {"af_fixed": sigma})
    table = scores(dict(a=main["a"], af_fixed=test["af_fixed"], ab=main["ab"]), labels)
    result.update(test_pct=table, adaptive_minus_fixed_pp=difference(table, "ab", "af_fixed"))
    return result


def alternate_fills(engine, samples, main, labels):
    new = engine.run("e9_joint", samples, FILLS, METHODS)
    tables = {}
    for i, spec in enumerate(FILLS):
        merged = {m: main[m].copy() for m in METHODS}
        for m in METHODS:
            merged[m][:, 2] = new[m][:, i]
        tables[spec["protocol"]["fill"]] = scores(merged, labels)
    return dict(note="Cross-fill generalization, no retraining. Same 2026 joint blocks. Only Joint "
                     "changes. Hold previous observed XYZ per joint/slot, first following if leading, "
                     "zero if no observation. Zeroed positions remain gaps to the frontend.",
                replacement_specs=FILLS, test_pct=tables)


def multiple_seeds(engine, samples, main, labels):
    rows = engine.run("e10_seeds", samples, OTHER_SEEDS, METHODS)
    tables = {"2026": scores({m: main[m] for m in METHODS}, labels)}
    for i, seed in enumerate((2027, 2028)):
        pred = {m: np.column_stack([main[m][:, 0], rows[m][:, 3*i:3*i+3]]) for m in METHODS}
        tables[str(seed)] = scores(pred, labels)
    return dict(note="Test perturbation seeds only; same trained A and clean predictions.",
                perturbation_seeds=[2026, 2027, 2028], **seed_stats(tables))


def strengths(engine, samples, main, labels):
    rows = engine.run("e11_levels", samples, OTHER_LEVELS, METHODS)
    points, trends = [], {}
    for i, (condition, levels) in enumerate(STRENGTHS.items()):
        for j, level in enumerate(levels):
            entry = dict(condition=condition, level=level, units="m" if i == 0 else "probability")
            for m in METHODS:
                pred = main[m][:, i+1] if j == 1 else rows[m][:, 2*i + j//2]
                entry[m + "_pct"] = float(100 * np.mean(pred == labels))
            points.append(entry)
        if i == 2:
            for m in METHODS:
                values = [x[m+"_pct"] for x in points[-3:]]
                diff = np.diff(values)
                trends[m] = dict(probabilities=list(levels), adjacent_pp=diff.tolist(),
                                 trend="flat" if not diff.any() else "nonincreasing" if (diff <= 0).all()
                                 else "nondecreasing" if (diff >= 0).all() else "mixed")
    return dict(note="Unchanged intermediate level taken from 2026 main run. No retuning.",
                rows=points[:-3], frame_trend=trends)


def run_stage(key, meta, out, compute):
    path = out / f"{key}.json"
    if path.exists():
        data = read(path)
        if data["meta"] != meta:
            raise ValueError(f"Different experiment in {path}; use a new --out directory")
        print("Already complete:", path, flush=True)
    else:
        print("Starting", key, flush=True)
        data = dict(meta=meta, **compute())
        write_json(path, data)
    if "rows" in data:
        csv_path = path.with_suffix(".csv")
        if not csv_path.exists():
            tmp = csv_path.with_suffix(".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8-sig") as handle:
                records = [dict(seed=meta["seed"], test_n=meta["test_n"],
                                **({"benchmark_n": data["benchmark_n"], "condition": data["condition"]}
                                   if key == "e6" else {}), **row) for row in data["rows"]]
                writer = csv.DictWriter(handle, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
            tmp.replace(csv_path)
    brief = {k: v for k, v in data.items() if k not in ("meta", "ids", "subject_sizes")}
    if key == "e13":
        brief = {k: {field: row[field] for field in ("improved", "declined", "tied")}
                 for k, row in data["summary"].items()}
    print(key, json.dumps(brief, ensure_ascii=False), flush=True)
    print("Saved", path, flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026")
    parser.add_argument("--out", type=Path, default=ROOT/"work_dir/supplement_2026")
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/WEIGHTS)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--through", type=int, choices=range(6, 14), default=13)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the E6-E13 run")
    if args.out.resolve() == args.run.resolve():
        parser.error("Use a separate output folder")
    args.device = "cuda"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    report, dev, nets = load_run(args)
    screen_path = args.run / "bilateral_dev.json"
    screen = read(screen_path)
    alpha = check_screen(report, read(args.run / "calibration.json"), screen)
    samples = test_split(args.raw)
    labels = np.array([y for _, y in samples])
    hashes = {m: digest(args.run / f"{m}.pt") for m in ("mamba", "reset")}
    settings = dict(seed=args.seed, alpha=alpha, stgcn=SHA256, refiners=hashes,
                    split=TEST_IDS_SHA256, protocols=report["protocols"], conditions=list(CONDITIONS),
                    torch=str(torch.__version__), numpy=np.__version__, device=args.device)
    saved = main_predictions(args, samples, settings, digest(screen_path))
    meta = dict(**settings, test_n=len(samples), train_seed=2026, retrained=False,
                train_window=96, inference="whole valid tracks, zero padded to 300",
                filter=BILATERAL_SPEC, gpu=torch.cuda.get_device_name(),
                sources={f: digest(args.run/f) for f in
                         ("bilateral_dev.json", "xsub_test.json", "bilateral_xsub.json")},
                models=dict(frozen="ST-GCN", a="Mamba", b="bilateral", ab="Mamba+B",
                            reset="Reset", reset_b="Reset+B", af_fixed="Mamba+fixed B"),
                schema=1)
    fingerprint = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.weights).cuda().requires_grad_(False)
    engine = Inference(model, nets, args, fingerprint)
    check = next(iter(engine.loader(dev[:4], STANDARD))).flatten(0, 1).cuda()
    for name, pred in engine.forward(check, METHODS, {}).items():
        if pred.view(4, 4).tolist() != screen["predictions"][name][:4]:
            raise ValueError(f"Dev replay mismatch for {name}")
    del check
    print("Source IDs, weights, summaries and development replay verified.", flush=True)

    def cost():
        nets["reset"].cpu()
        try:
            return benchmark(model, nets["mamba"], samples, alpha, args.seed)
        finally:
            nets["reset"].cuda()

    def reset_b():
        new = engine.run("e7_reset_b", samples, STANDARD, ["reset_b"])
        table = scores({**{m: saved[m] for m in ("reset", "a", "ab")}, **new}, labels)
        return dict(test_pct=table, ab_minus_reset_b_pp=difference(table, "ab", "reset_b"))

    stages = [cost, reset_b, lambda: fixed_control(engine, dev, screen, samples, saved, labels),
              lambda: alternate_fills(engine, samples, saved, labels),
              lambda: multiple_seeds(engine, samples, saved, labels),
              lambda: strengths(engine, samples, saved, labels),
              lambda: paired_bootstrap(saved, labels, [p.stem for p, _ in samples]),
              lambda: class_stats(saved, labels)]
    for i, stage in enumerate(stages, 6):
        if i > args.through:
            break
        run_stage(f"e{i}", meta, args.out, stage)


if __name__ == "__main__":
    main()
