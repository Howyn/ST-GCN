"""Shared data selection and frozen feature cache for the module A screen."""
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from net.mamba_probe import classify, frozen_features
from ntu60_eval import Skeletons, split_samples


CONDITIONS = ("clean", "gaussian", "joint_block20", "frame_block20")
DEV_SUBJECTS = {13, 28}
TRAIN_HASH = "b1d2e8638615e0895033a908fa63655f061016272cfedca595d5ea530370cc55"


def select_samples(raw, seed, smoke):
    samples = split_samples(raw, training=True)
    ids = "\n".join(p.stem for p, _ in samples)
    if hashlib.sha256(ids.encode()).hexdigest() != TRAIN_HASH:
        raise ValueError(f"Expected the 40,091 NTU60 X-Sub training IDs, got {len(samples)}. Check {raw}")
    rng = np.random.default_rng(seed)
    train, dev = [], []
    for label in range(60):
        group = [item for item in samples if item[1] == label]
        rng.shuffle(group)
        held = [item for item in group if int(item[0].stem[9:12]) in DEV_SUBJECTS]
        fit = [item for item in group if int(item[0].stem[9:12]) not in DEV_SUBJECTS]
        train.extend(fit[:4 if smoke else 80])
        dev.extend(held[:1 if smoke else 20])
    return train, dev


class ProbeClips(Dataset):
    """One fixed condition per fit clip, all four on each development clip."""
    def __init__(self, samples, seed, train):
        self.samples = samples
        self.train = train
        self.views = ([Skeletons(samples, [c], seed) for c in CONDITIONS] if train
                      else [Skeletons(samples, CONDITIONS, seed)])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        data, label = self.views[index % len(self.views)][index]
        return np.stack(list(data.values())), label


@torch.no_grad()
def encode(model, clips, args):
    # Keep at most 16 skeletons in one backbone pass, including development views.
    views = 1 if clips.train else len(CONDITIONS)
    loader = DataLoader(clips, batch_size=16 // views, num_workers=args.workers,
                        pin_memory=args.device == "cuda")
    cache = None
    cursor = 0
    for i, (inputs, _) in enumerate(loader):
        x = inputs.flatten(0, 1).to(args.device, non_blocking=True)
        features = frozen_features(model, x, block=args.block)
        if cache is None:
            torch.testing.assert_close(classify(model, features[0]), model(x), rtol=0, atol=0)
            cache = [torch.empty((len(clips) * views, *f.shape[1:]), dtype=f.dtype)
                     for f in features]
        for dest, src in zip(cache, features):
            dest[cursor:cursor + len(x)].copy_(src)
        cursor += len(x)
        if i % 50 == 0 or i + 1 == len(loader):
            print(f"Encoded {cursor}/{len(clips) * views}", flush=True)
    labels = torch.tensor([label for _, label in clips.samples]).repeat_interleave(views)
    return (*cache, labels)


def batches(cache, order, device, batch_size=64):
    for indices in order.split(batch_size):
        yield tuple(t.index_select(0, indices).to(device) for t in cache)
