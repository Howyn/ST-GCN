"""Causal ST-GCN with a joint-wise temporal operator in block 7."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from net.mamba_probe import Mamba1
from net.utils.graph import Graph
from net.utils.tgcn import ConvTemporalGraphical


RESIDUAL_VARIANTS = ("conv_residual", "mamba_residual")
PART_VARIANTS = ("conv_parts", "mamba_parts")
RESIDUAL_SCALE = 0.1
# NTU's 1-based joint IDs grouped by torso/head and the four limbs.
NTU_PARTS = ((1, 2, 3, 4, 21), (5, 6, 7, 8, 22, 23), (9, 10, 11, 12, 24, 25),
             (13, 14, 15, 16), (17, 18, 19, 20))


def center_observed_joints(x):
    """Subtract each frame/person's visible-joint centroid, keeping missing joints at zero."""
    observed = x.ne(0).any(dim=1, keepdim=True)
    center = x.sum(dim=3, keepdim=True) / observed.sum(dim=3, keepdim=True).clamp_min(1)
    return (x - center).masked_fill(~observed, 0)


class ChannelNorm(nn.LayerNorm):
    """Normalize channels at each frame, joint and person independently."""

    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1).contiguous()


class JointMixer(nn.Module):
    def __init__(self, channels, variant):
        super().__init__()
        self.embed = nn.Linear(channels, 32, bias=False)
        if variant == "mamba":
            self.mixer = Mamba1(width=32, states=8, kernel=4, expand=1)
        elif variant == "conv":
            self.mixer = nn.Conv1d(32, 32, 4)
        else:
            self.mixer = nn.GRU(32, 22, batch_first=True)
        self.project = nn.Linear(22 if variant == "gru" else 32, channels, bias=False)

    def forward(self, x, state, streaming):
        n, c, t, v = x.shape
        tokens = self.embed(x.permute(0, 3, 2, 1).reshape(n * v, t, c))
        if isinstance(self.mixer, nn.Conv1d):
            signal = tokens.transpose(1, 2)
            history = F.pad(signal, (3, 0)) if state is None else torch.cat((state, signal), dim=-1)
            tokens = F.silu(self.mixer(history)).transpose(1, 2)
            state = history[..., -3:].clone(memory_format=torch.contiguous_format) if streaming else None
        elif isinstance(self.mixer, nn.GRU):
            # Keep the comparison runnable on cuDNN builds without BF16 GRU support.
            with torch.autocast(device_type=x.device.type, enabled=False):
                tokens, state = self.mixer(tokens.to(self.mixer.weight_ih_l0.dtype), state)
        elif streaming:
            tokens, state = self.mixer(tokens, state=state, return_state=True)
        else:
            tokens = self.mixer(tokens)
        return self.project(tokens).reshape(n, v, t, c).permute(0, 3, 2, 1), state


class PartMixer(JointMixer):
    """Maintain one temporal track per body part and one for the whole body."""

    def __init__(self, channels, variant):
        super().__init__(channels, variant)
        local = torch.zeros(25, len(NTU_PARTS))
        for index, joints in enumerate(NTU_PARTS):
            local[[joint - 1 for joint in joints], index] = 1
        self.register_buffer("membership", torch.cat((local, torch.ones(25, 1)), dim=1))
        self.register_buffer("part_index", local.argmax(dim=1))

    def pool(self, features, observed):
        # Observations come from raw XYZ before centering and any learned transforms.
        counts = observed.to(features.dtype) @ self.membership
        sums = features.masked_fill(~observed[:, None], 0) @ self.membership
        return sums / counts[:, None].clamp_min(1)

    def forward(self, x, state, streaming, observed):
        tokens = self.pool(x, observed)
        update, state = super().forward(tokens, state, streaming)
        local = update[..., :-1].index_select(-1, self.part_index)
        return (local + update[..., -1:]) * 0.5, state


class CausalBlock(nn.Module):
    def __init__(self, incoming, outgoing, partitions, stride, residual, mixer, dropout):
        super().__init__()
        self.gcn = ConvTemporalGraphical(incoming, outgoing, partitions)
        self.pre = ChannelNorm(outgoing)
        self.post = nn.Sequential(ChannelNorm(outgoing), nn.Dropout(dropout))
        self.stride = stride
        self.project = None
        self.residual = residual
        if residual and incoming != outgoing:
            self.project = nn.Sequential(nn.Conv2d(incoming, outgoing, 1), ChannelNorm(outgoing))
        self.branch = None
        self.part_context = mixer in PART_VARIANTS
        if self.part_context:
            self.branch = PartMixer(outgoing, mixer.removesuffix("_parts"))
        elif mixer in RESIDUAL_VARIANTS:
            self.branch = JointMixer(outgoing, mixer.removesuffix("_residual"))
        self.joint_mixer = mixer in ("mamba", "gru")
        self.temporal = (JointMixer(outgoing, mixer) if self.joint_mixer
                         else nn.Conv2d(outgoing, outgoing, (9, 1), stride=(stride, 1)))

    def forward(self, x, adjacency, offset, state, streaming, observed=None):
        # Offset counts inputs to this block, rather than frames at the camera.
        phase = -offset % self.stride
        features, _ = self.gcn(x, adjacency)
        features = self.pre(features).relu()
        branch_state = None
        if self.branch is not None and state is not None:
            state, branch_state = state
        if self.joint_mixer:
            y, state = self.temporal(features, state, streaming)
        else:
            if state is None:
                state = features.new_zeros(features.size(0), features.size(1), 8, features.size(3))
            history = torch.cat((state, features), dim=2)
            state = history[:, :, -8:].clone(memory_format=torch.contiguous_format) if streaming else None
            if phase >= x.size(2):
                return features[:, :, :0], state
            y = self.temporal(history[:, :, phase:])
        if self.branch is not None:
            if self.part_context:
                update, branch_state = self.branch(features, branch_state, streaming, observed)
            else:
                update, branch_state = self.branch(features, branch_state, streaming)
            y = y + RESIDUAL_SCALE * update
            state = (state, branch_state) if streaming else None
        y = self.post(y)
        if self.residual:
            residual = x[:, :, phase::self.stride]
            y = y + (residual if self.project is None else self.project(residual))
        return y.relu(), state


@dataclass(frozen=True)
class StreamState:
    frames: int
    layers: tuple
    feature_sum: torch.Tensor
    last_logits: torch.Tensor


class OnlineSTGCN(nn.Module):
    """Input is (N, C, T, V, M). Return logits for every input timestamp."""

    output_stride = 4
    wait_frames = 0  # Additional frames after the first observation.

    def __init__(self, variant="mamba", *, in_channels=3, num_class=60, dropout=0.5,
                 channels=(64, 128, 256), coordinates="legacy"):
        super().__init__()
        if variant not in ("conv", "mamba", "gru", *RESIDUAL_VARIANTS, *PART_VARIANTS):
            raise ValueError(f"Unknown temporal operator: {variant}")
        if coordinates not in {"legacy", "centered"}:
            raise ValueError(f"Unknown coordinate representation: {coordinates}")
        self.coordinates = coordinates
        self.register_buffer("A", torch.tensor(Graph(layout="ntu-rgb+d", strategy="spatial").A,
                                               dtype=torch.float32))
        self.input_norm = (nn.LayerNorm(in_channels * self.A.size(1))
                           if coordinates == "legacy" else nn.Identity())
        self.blocks = nn.ModuleList()
        self.edge_importance = nn.ParameterList()
        widths = [channels[0]] * 4 + [channels[1]] * 3 + [channels[2]] * 3
        for index, (incoming, outgoing) in enumerate(zip([in_channels] + widths, widths), start=1):
            self.blocks.append(CausalBlock(incoming, outgoing, len(self.A),
                                           2 if index in (5, 8) else 1, index != 1,
                                           variant if index == 7 else "conv", dropout if index > 1 else 0))
            self.edge_importance.append(nn.Parameter(torch.ones_like(self.A)))
        self.classifier = nn.Linear(widths[-1], num_class)

    def forward(self, x):
        """One-shot causal forward for training or evaluation."""
        return self._forward(x, None, streaming=False)[0]

    @torch.inference_mode()
    def stream(self, x, state=None):
        """Consume a chunk (T >= 1). Pass None at each new clip or tracking reset.

        A zero-filled frame represents a missing observation and advances time.
        Each state belongs to one stream (or a fixed ordered batch of streams).
        """
        if self.training:
            raise RuntimeError("Call eval() before streaming")
        return self._forward(x, state, streaming=True)

    def _forward(self, x, state, streaming):
        n, c, t, v, m = x.shape
        if t == 0:
            raise ValueError("Expected at least one input frame")
        start = 0 if state is None else state.frames
        if state is not None and (state.last_logits.size(0) != n or state.layers[0].size(0) != n * m):
            raise ValueError("Start a new stream when batch size or person slots change")
        observed = None
        if self.blocks[6].part_context:
            # Only block 5 has downsampled before block 7; it emits even global frames.
            observed = x[:, :, (-start % 2)::2].ne(0).any(dim=1).permute(0, 3, 1, 2).reshape(n * m, -1, v)
        if self.coordinates == "centered":
            x = center_observed_joints(x)
        x = x.permute(0, 4, 2, 3, 1).reshape(n * m, t, v * c)
        x = self.input_norm(x).reshape(n * m, t, v, c).permute(0, 3, 1, 2)
        caches = [None] * len(self.blocks) if state is None else list(state.layers)
        offset = start
        for i, (block, importance) in enumerate(zip(self.blocks, self.edge_importance)):
            if x.size(2) == 0:
                break
            x, caches[i] = block(x, self.A * importance, offset, caches[i], streaming,
                                 observed=observed if block.part_context else None)
            offset = (offset + block.stride - 1) // block.stride

        previous_steps = (start + self.output_stride - 1) // self.output_stride
        if x.size(2):
            steps = x.reshape(n, m, x.size(1), x.size(2), v).mean(dim=(1, 4)).transpose(1, 2)
            # Keep running sums in float32 for low-precision inference/training.
            sums = steps.cumsum(dim=1, dtype=torch.promote_types(steps.dtype, torch.float32))
            if state is not None:
                sums = sums + state.feature_sum[:, None]
            counts = torch.arange(previous_steps + 1, previous_steps + 1 + steps.size(1),
                                  device=x.device)
            logits = self.classifier((sums / counts[:, None]).to(self.classifier.weight.dtype))
            feature_sum = sums[:, -1].clone() if streaming else None
            if state is not None:
                logits = torch.cat((state.last_logits[:, None], logits), dim=1)
        else:
            logits = state.last_logits[:, None]
            feature_sum = state.feature_sum

        timestamps = torch.arange(start, start + t, device=x.device)
        positions = timestamps // self.output_stride - max(0, previous_steps - 1)
        output = logits.index_select(1, positions)
        updated = (StreamState(start + t, tuple(caches), feature_sum, logits[:, -1].clone())
                   if streaming else None)
        return output, updated
