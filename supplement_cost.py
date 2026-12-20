"""E6: time complete GPU inference, and report a separate partial arithmetic estimate."""
import copy
from time import perf_counter

import numpy as np
import torch
from torch import nn

from net.pose_refiner import runs, tracks
from net.temporal_bilateral import bilateral_tracks
from net.utils.tgcn import ConvTemporalGraphical
from ntu60_eval import Skeletons
from probe_refiner import apply_correction
from supplement_stats import METHODS


def backbone_macs(model, example):
    # Profile a copy: THOP installs module buffers. Only MACs, excluding BN and pooling.
    import thop
    net = copy.deepcopy(model).eval()
    graph = []

    def graph_hook(module, inputs, output):
        graph.append(output[0].numel() * module.kernel_size * inputs[0].shape[-1])

    for module in net.modules():
        if isinstance(module, ConvTemporalGraphical):
            module.register_forward_hook(graph_hook)

    def skip(*args):
        pass

    conv, _ = thop.profile(net, inputs=(example,), verbose=False,
                           custom_ops={nn.BatchNorm1d: skip, nn.BatchNorm2d: skip})
    if len(graph) != len(net.st_gcn_networks) or conv <= 0:
        raise ValueError("THOP incomplete ST-GCN profile")
    return int(conv), sum(graph)


def frontend_flops(clip):
    """Count padded mixer arithmetic for one clip, including the cropped conv tail."""
    _, _, valid = tracks(clip)
    lengths = runs(valid)[2]
    padded = sum(len(chunk) * int(chunk.max()) for chunk in lengths.split(384) if len(chunk))
    # Linear layers per direction: embed, signal/gate, x_proj, dt_proj, out_proj.
    linear = 6*32 + 32*64 + 32*(2+8+8) + 2*32 + 32*32
    conv_macs = (padded + 3*len(lengths)) * 32*4
    # Two directions, one head. Approximate writes, state recurrence and readout.
    a = 2 * (2 * (padded*linear + conv_macs) + padded*32*3) + 2*padded*32*8*5
    _, _, t, v, m = clip.shape
    # Dense five-frame implementation including padded locations. Per neighbor:
    # 3 subtracts, 3 squares + 2 adds, 3 scalar ops on distances, 3 weighted products.
    # Per center: 4 weight additions, 12 XYZ additions, 3 divisions, 3 residual adds.
    b = v*m*(6*(t-2) + (5*14 + 4 + 12 + 3 + 3)*(t-4))
    return a, b


@torch.no_grad()
def benchmark(model, refiner, samples, alpha, seed, count=128, warmup=10, rounds=4):
    if count % 16 or count > len(samples):
        raise ValueError("E6 requires complete batches of 16")
    indices = np.random.default_rng(seed).permutation(len(samples))[:count]
    selected = [samples[i] for i in indices]
    dataset = Skeletons(selected, ["clean"], seed)
    host = torch.from_numpy(np.stack([d["clean"] for d, _ in dataset]))
    conv, graph = backbone_macs(model, host[:1].cuda())
    a_ops, b_ops = np.mean([frontend_flops(clip[None]) for clip in host], axis=0)
    base_params = sum(p.numel() for p in model.parameters())
    added = sum(p.numel() for p in refiner.parameters())
    rows = []
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for name in METHODS:
            use_a, use_b = name in ("a", "ab"), name in ("b", "ab")
            refiner.to("cuda" if use_a else "cpu")

            def forward(x):
                if use_a:
                    x = apply_correction(x, refiner.refine(x), alpha)
                if use_b:
                    x = bilateral_tracks(x)
                return model(x)

            def measure(bs, repeat):
                batches = host.split(bs)
                x = batches[0].cuda()
                for i in range(warmup):
                    forward(x)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                ms = []
                for _ in range(repeat):
                    for batch in batches:
                        del x
                        x = batch.cuda()
                        torch.cuda.synchronize()
                        start = perf_counter()
                        out = forward(x)
                        torch.cuda.synchronize()
                        ms.append((perf_counter()-start)*1000)
                        del out
                return np.asarray(ms), torch.cuda.max_memory_allocated() / 2**20

            lat, peak1 = measure(1, 1)
            batch_ms, peak16 = measure(16, rounds)
            extra = added if use_a else 0
            flops = 2*(conv+graph) + use_a*a_ops + use_b*b_ops
            row = dict(model=name, total_params=base_params+extra, added_params=extra,
                       partial_gflops_bs1=float(flops/1e9), mean_ms=float(lat.mean()),
                       p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95)),
                       clips_per_sec_bs16=float(16000/batch_ms.mean()),
                       peak_allocated_mib_bs1=peak1, peak_allocated_mib_bs16=peak16)
            rows.append(row)
            print("E6", row, flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old
        refiner.cuda()
    import thop
    return dict(rows=rows, benchmark_n=count, ids=[p.stem for p, _ in selected],
                condition="clean", input_shape=[3, 300, 25, 2], dtype="FP32, TF32 disabled",
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                warmup_per_batch_size=warmup, latency_calls=count, throughput_calls=count//16*rounds,
                timing="Synchronized wall clock, input GPU tensor to logits, including frontend. "
                       "Excludes disk, sampling and H2D. Peak PyTorch allocated MiB includes model and input.",
                thop_version=getattr(thop, "__version__", "unknown"),
                backbone_conv_macs=conv, graph_einsum_macs=graph,
                a_approx_flops_bs1=float(a_ops), b_approx_flops_bs1=float(b_ops),
                scope="Partial estimates per clip, 1 MAC = 2 FLOPs. THOP Conv2d + dense graph einsum. "
                      "A: padded linear/conv and approximate state arithmetic. B: second differences "
                      "and dense five-frame arithmetic. Excludes BN, pooling, nonlinearities, exp, "
                      "median, indexing, masks, some pointwise operations and memory traffic.")
