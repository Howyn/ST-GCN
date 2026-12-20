"""Evaluate a frozen public SmoothNet front end on the original NTU60 protocol."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import shutil

import numpy as np
import torch
from torch import nn

from calibrate_refiner import load_run
from eval_bilateral import check_screen
from eval_refiner import write_json
from net.temporal_bilateral import bilateral_tracks
from ntu60_eval import RAW, ROOT, SHA256, TEST_IDS_SHA256, WEIGHTS, load_model, test_split
from probe_data import CONDITIONS
from probe_sg import BILATERAL_SPEC
from supplement import digest, main_predictions, read
from supplement_stats import METHODS, paired_bootstrap, scores
from supplement_views import STANDARD, Inference


# Published MMHuman3D configuration smoothnet_windowsize8, trained on 3DPW/SPIN.
CHECKPOINT_URL = ("https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/"
                  "smoothnet/smoothnet_windowsize8.pth.tar?versionId="
                  "CAEQPhiBgMDo0s7shhgiIDgzNTRmNWM2ZWEzYTQyYzRhNzUwYTkzZWZkMmU5MWEw")
CHECKPOINT_SHA256 = "36e48ca1c4dc21b425ffed2346dba8131536653bc8e7364724dbe4de9545671c"
WINDOW = 8
CONTROL_METHODS = ("smoothnet", "smoothnet_b")
PAIRS = (("a", "smoothnet"), ("ab", "smoothnet_b"))
SPEC = dict(name="SmoothNet", checkpoint="MMHuman3D 3DPW-SPIN", window=WINDOW, stride=1,
            coordinate_adapter="same-person NTU SpineBase relative XYZ in metres, restore original root",
            aggregate="uniform overlap average", mask="input-observed joint and root in entire window",
            no_window="original coordinate", root="unchanged")


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(512, 512)
        self.linear2 = nn.Linear(512, 512)
        self.activation = nn.LeakyReLU(0.2)

    def forward(self, x):
        residual = self.activation(self.linear1(x))
        return x + self.activation(self.linear2(residual))


class SmoothNet(nn.Module):
    """Evaluation graph of the public weight file. Dropout is inactive at inference."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(WINDOW, 512), nn.LeakyReLU(0.1))
        self.res_blocks = nn.Sequential(*(ResidualBlock() for _ in range(5)))
        self.decoder = nn.Linear(512, WINDOW)

    def forward(self, windows):
        return self.decoder(self.res_blocks(self.encoder(windows)))


def load_smoothnet(path, device):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".partial")
        print(f"Downloading MMHuman3D SmoothNet weights to {path}", flush=True)
        with urlopen(CHECKPOINT_URL, timeout=50) as source, part.open("wb") as target:
            shutil.copyfileobj(source, target)
        if digest(part) != CHECKPOINT_SHA256:
            raise ValueError("Downloaded SmoothNet checkpoint digest mismatch")
        part.replace(path)
    if digest(path) != CHECKPOINT_SHA256:
        raise ValueError(f"Wrong public checkpoint at {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = SmoothNet()
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    print(f"Verified SmoothNet SHA256={CHECKPOINT_SHA256}", flush=True)
    return net.to(device).eval().requires_grad_(False)


def smooth_observed(x, model):
    """Average valid stride-one SmoothNet windows without bridging padded gaps."""
    n, c, t, v, m = x.shape
    if t < WINDOW:
        return x.clone()
    observed = x.ne(0).any(1)
    root = x[:, :, :, :1]
    centered = (x-root).permute(0, 4, 3, 2, 1).reshape(-1, t, c)
    valid = (observed & observed[:, :, :1]).permute(0, 3, 2, 1).reshape(-1, t)
    valid_windows = valid.unfold(1, WINDOW, 1).all(-1)
    # The root itself maps to zero in this representation. Keep its original motion.
    valid_windows.reshape(n, m, v, -1)[:, :, 0] = False
    tracks, starts = torch.where(valid_windows)
    total = torch.zeros_like(centered).reshape(-1, c)
    count = x.new_zeros(centered.shape[0]*t)
    offset = torch.arange(WINDOW, device=x.device)
    for tr, start in zip(tracks.split(8192), starts.split(8192)):
        if not len(tr):
            break
        time = start[:, None]+offset
        pred = model(centered[tr[:, None], time].transpose(1, 2)).transpose(1, 2)
        ix = tr*t + start
        ones = count.new_ones(len(ix))
        for j in range(WINDOW):
            total.index_add_(0, ix+j, pred[:, j])
            count.index_add_(0, ix+j, ones)
    average = (total / count.clamp_min(1)[:, None]).view(n, m, v, t, c)
    restored = average.permute(0, 4, 3, 2, 1)+root
    applied = count.view(n, m, v, t).permute(0, 3, 2, 1)
    return torch.where(applied[:, None] > 0, restored, x)


class SmoothNetInference(Inference):
    def forward(self, x, names, fixed):
        smoothed = smooth_observed(x, self.nets["smoothnet"])
        result = {}
        for name in names:
            if name == "smoothnet":
                data = smoothed
            elif name == "smoothnet_b":
                data = bilateral_tracks(smoothed)
            else:
                raise ValueError(f"Unknown SmoothNet variant {name}")
            logits = self.model(data)
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite logits for {name}")
            result[name] = logits.argmax(1).cpu()
        return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/WEIGHTS)
    parser.add_argument("--run", type=Path, default=ROOT/"work_dir/refiner_probe/screen_2026")
    parser.add_argument("--out", type=Path, default=ROOT/"work_dir/smoothnet_control_2026")
    parser.add_argument("--smoothnet", type=Path, default=ROOT/"models/smoothnet_windowsize8.pth.tar")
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
    del nets
    screen = args.run/"bilateral_dev.json"
    alpha = check_screen(report, read(args.run/"calibration.json"), read(screen))
    samples = test_split(args.raw)
    labels = np.asarray([label for _, label in samples])
    settings = dict(seed=args.seed, alpha=alpha, stgcn=SHA256,
                    refiners={name: digest(args.run/f"{name}.pt") for name in ("mamba", "reset")},
                    split=TEST_IDS_SHA256, protocols=report["protocols"], conditions=list(CONDITIONS),
                    torch=str(torch.__version__), numpy=np.__version__, device=args.device)
    original = main_predictions(args, samples, settings, digest(screen))
    meta = dict(**settings, schema=1, test_n=len(samples), smoothnet=SPEC, checkpoint_sha256=CHECKPOINT_SHA256,
                checkpoint_url=CHECKPOINT_URL, bilateral=BILATERAL_SPEC, gpu=torch.cuda.get_device_name(),
                sources={name: digest(args.run/name)
                         for name in ("bilateral_dev.json", "xsub_test.json", "bilateral_xsub.json")})
    fingerprint = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    smoothnet = load_smoothnet(args.smoothnet, args.device)
    engine = SmoothNetInference(load_model(args.weights).cuda().requires_grad_(False),
                                 {"smoothnet": smoothnet}, args, fingerprint)
    fresh = engine.run("smoothnet_xsub", samples, STANDARD, CONTROL_METHODS)
    rows = {**{m: original[m] for m in METHODS}, **fresh}
    accuracy = scores(rows, labels)
    intervals = paired_bootstrap(rows, labels, [p.stem for p, _ in samples], pairs=PAIRS)
    for row in [*accuracy.values(), *intervals["comparisons"].values()]:
        row["three_conditions_includes_frame_boundary"] = row.pop("mean_corrupted")
    result = dict(meta=meta, top1_pct=accuracy, paired_intervals=intervals,
                  smoothnet_params=sum(p.numel() for p in smoothnet.parameters()),
                  primary_conditions=["gaussian", "joint_block20"], frame="boundary condition",
                  scope="Frozen published SmoothNet checkpoint transferred to NTU60, no NTU fine-tuning.")
    output = args.out/"xsub_smoothnet_control.json"
    write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
