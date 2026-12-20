"""Mamba-1 temporal adapter for frozen ST-GCN features.

Independent PyTorch implementation of Gu & Dao (COLM 2024), algorithm 2.
Parameter names follow state-spaces/mamba, mamba_ssm/modules/mamba_simple.py.
Includes the real-valued forward path and optional streaming state.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


BLOCK_CHANNELS = {7: 128, 10: 256}


class Mamba1(nn.Module):
    def __init__(self, width=64, states=16, kernel=4, expand=2, reset=False):
        super().__init__()
        inner = expand * width
        self.reset = reset
        self.rank = math.ceil(width / 16)
        self.states = states
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.conv1d = nn.Conv1d(inner, inner, kernel, groups=inner, padding=kernel - 1)
        self.x_proj = nn.Linear(inner, self.rank + 2 * states, bias=False)
        self.dt_proj = nn.Linear(self.rank, inner)
        self.out_proj = nn.Linear(inner, width, bias=False)
        self.D = nn.Parameter(torch.ones(inner))
        # The reset variant never uses the transition matrix.
        decay = torch.arange(1., states + 1).log().repeat(inner, 1)
        self.A_log = nn.Parameter(decay, requires_grad=not reset)
        with torch.no_grad():
            bound = 1 / math.sqrt(self.rank)
            self.dt_proj.weight.uniform_(-bound, bound)
            step = torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.dt_proj.bias.copy_(step.expm1().log())

    def forward(self, tokens, *, state=None, return_state=False):
        if state is not None and not return_state:
            raise ValueError("Set return_state=True when continuing a stream")
        signal, gate = self.in_proj(tokens).chunk(2, dim=-1)
        if return_state:
            signal = signal.transpose(1, 2)
            context = self.conv1d.kernel_size[0] - 1
            previous = signal.new_zeros((*signal.shape[:2], context)) if state is None else state[0]
            signal = torch.cat((previous, signal), dim=-1)
            causal = F.conv1d(signal, self.conv1d.weight, self.conv1d.bias, groups=self.conv1d.groups)
            # Own the cache storage even when the supplied chunk is long.
            tail = signal[..., signal.size(-1) - context:].clone()
        else:
            causal = self.conv1d(signal.transpose(1, 2))[..., :tokens.size(1)]
        u = F.silu(causal.transpose(1, 2))
        low, b, c = self.x_proj(u).split([self.rank, self.states, self.states], dim=-1)
        dt = F.softplus(self.dt_proj(low))
        writes = (dt * u).unsqueeze(-1) * b.unsqueeze(-2)
        if self.reset:
            history = writes
            hidden = None
        else:
            retention = torch.exp(-dt.unsqueeze(-1) * self.A_log.exp())
            # Unbind once so backward doesn't scatter a full sequence for each step.
            history = []
            hidden = torch.zeros_like(writes[:, 0]) if state is None else state[1]
            for keep, write in zip(retention.unbind(1), writes.unbind(1)):
                hidden = keep * hidden + write
                history.append(hidden)
            history = torch.stack(history, dim=1)
        y = (history * c.unsqueeze(-2)).sum(-1) + self.D * u
        output = self.out_proj(y * F.silu(gate))
        return (output, (tail, hidden)) if return_state else output


@torch.no_grad()
def frozen_features(model, x, block=10):
    """Always pool block 10 for the base path. Only the side branch changes."""
    n, _, t, _, m = x.shape
    features, temporal = model.forward_features(x, tap_block=block)
    steps = temporal.size(2)
    pooled = F.avg_pool2d(features, features.shape[2:]).view(n, m, -1).mean(1)
    tokens = temporal.transpose(1, 2).reshape(n, m, steps, BLOCK_CHANNELS[block])
    # NTU60: one stride-2 block at tap 7, two at tap 10.
    present = x.ne(0).any(dim=(1, 3)).transpose(1, 2)
    valid = present.reshape(n, m, steps, t // steps).any(-1)
    return pooled, tokens, valid


class TemporalAdapter(nn.Module):
    """Apply a pooled residual before the unchanged 256-to-60 classifier."""
    def __init__(self, reset=False, block=10):
        super().__init__()
        channels = BLOCK_CHANNELS[block]
        self.down = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 64, bias=False))
        self.mixer = Mamba1(reset=reset)
        self.norm = nn.LayerNorm(64)
        self.drop = nn.Dropout(0.1)
        self.up = nn.Linear(64, 256, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, pooled, tokens, valid):
        mask = valid.flatten(0, 1).unsqueeze(-1)
        z = self.down(tokens.flatten(0, 1)) * mask
        z = self.norm(self.mixer(z)) * mask
        per_person = z.sum(1) / mask.sum(1).clamp_min(1)
        delta = self.up(self.drop(per_person)).view(*valid.shape[:2], -1).mean(1)
        return pooled + 0.1 * delta


def classify(model, pooled):
    return model.fcn(pooled[:, :, None, None]).flatten(1)
