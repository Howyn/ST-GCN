"""Context-only bidirectional trajectory prediction with adaptive residual scaling."""
import torch
from torch import nn
from torch.nn import functional as F

from net.mamba_probe import Mamba1
from net.pose_refiner import runs
from net.utils.graph import Graph


def neighbor_adjacency():
    adjacency = torch.zeros(25, 25)
    for i, j in Graph(layout="ntu-rgb+d", strategy="uniform").edge:
        if i != j:
            adjacency[i, j] = adjacency[j, i] = 1
    return adjacency


def neighbor_features(raw, adjacency, degrees):
    """Neighbor means from raw observations, excluding self and filled values."""
    valid = raw.ne(0).any(1).to(raw.dtype)
    sums = torch.einsum("vj,nctjm->nctvm", adjacency, raw)
    count = torch.einsum("vj,ntjm->ntvm", adjacency, valid)
    return sums / count[:, None].clamp_min(1), count / degrees[None, None, :, None]


class ContextRefiner(nn.Module):
    def __init__(self, mixer="mamba"):
        super().__init__()
        adjacency = neighbor_adjacency()
        self.register_buffer("adjacency", adjacency, persistent=False)
        self.register_buffer("neighbors", adjacency.sum(1), persistent=False)
        self.embed = nn.Linear(6, 32)
        if mixer == "mamba":
            self.mixer = Mamba1(width=32, states=8, kernel=4, expand=1)
            self.project = nn.Identity()
        elif mixer == "gru":
            self.mixer = nn.GRU(32, 21, batch_first=True)
            self.project = nn.Linear(21, 32)
        else:
            raise ValueError(f"Unknown mixer: {mixer}")
        self.reference_head = nn.Sequential(nn.Linear(68, 24), nn.SiLU(), nn.Linear(24, 3))
        self.gate = nn.Sequential(nn.Linear(13, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.reference_head[-1].weight)
        nn.init.zeros_(self.reference_head[-1].bias)
        nn.init.constant_(self.gate[-1].bias, -1.0)

    @staticmethod
    def flatten_xyz(x):
        return x.permute(0, 4, 3, 2, 1).flatten(0, 2)

    @staticmethod
    def flatten_scalar(x):
        return x.permute(0, 3, 2, 1).flatten(0, 2)

    def _strict_history(self, xyz, lengths, *, skip_missing_motion=False):
        t = torch.arange(xyz.size(1), device=xyz.device)
        reverse = (lengths[:, None] - 1 - t).clamp_min(0)
        inputs = torch.cat((xyz, xyz.gather(1, reverse[..., None].expand_as(xyz))))
        velocity = F.pad(inputs.diff(dim=1), (0, 0, 1, 0))
        if skip_missing_motion:
            valid = inputs.ne(0).any(-1)
            adjacent = F.pad(valid[:, 1:] & valid[:, :-1], (1, 0))
            velocity = velocity * adjacent[..., None]
        tokens = self.embed(torch.cat((inputs / 3.0, velocity / 0.02), dim=-1).clamp(-10, 10))
        features = self.mixer(tokens)
        if isinstance(features, tuple):
            features = features[0]
        features = self.project(features)
        # Next prediction uses only the prior state in each directional sequence.
        history = F.pad(features[:, :-1], (0, 0, 1, 0))
        left, right = history.chunk(2, dim=0)
        right = right.gather(1, reverse[..., None].expand_as(right))
        active = t < lengths[:, None]
        return left * (active & (t > 0))[..., None], right * (t+1 < lengths[:, None])[..., None]

    def forward(self, xyz, neighbors, availability, observed, lengths, *, fixed_gain=None,
                history_xyz=None):
        t = torch.arange(xyz.size(1), device=xyz.device)
        active = t < lengths[:, None]
        has_left = active & (t > 0)
        has_right = t+1 < lengths[:, None]
        spatial = availability > 0
        # An interpolated neighbor in time can depend on the target itself.
        # When interpolating, keep the directional reference on raw observations.
        timeline = xyz if history_xyz is None else history_xyz
        left, right = self._strict_history(timeline, lengths, skip_missing_motion=history_xyz is not None)
        previous = F.pad(timeline[:, :-1], (0, 0, 1, 0))
        following = F.pad(timeline[:, 1:], (0, 0, 0, 1))
        if history_xyz is not None:
            has_left = has_left & previous.ne(0).any(-1)
            has_right = has_right & following.ne(0).any(-1)
        prior_count = has_left.int() + has_right.int() + spatial.int()
        prior = (previous * has_left[..., None] + following * has_right[..., None]
                 + neighbors * spatial[..., None]) / prior_count.clamp_min(1)[..., None]
        spatial_feat = torch.cat((neighbors / 3.0, availability[..., None]), dim=-1)
        reference = prior + 0.1 * self.reference_head(torch.cat((left, right, spatial_feat), dim=-1))
        residual = reference - xyz
        prev_delta = (previous-xyz) * has_left[..., None]
        next_delta = (following-xyz) * has_right[..., None]
        neighbor_delta = (neighbors-xyz) * spatial[..., None]
        gate_features = torch.cat((residual / 0.05, prev_delta / 0.05, next_delta / 0.05,
                                   neighbor_delta / 0.30, observed[..., None]), dim=-1)
        gain = self.gate(gate_features.clamp(-10, 10)).sigmoid() if fixed_gain is None else fixed_gain
        usable = active & (prior_count > 0)
        output = xyz + gain * residual * usable[..., None]
        return output, reference, usable

    def refine(self, raw, prepared, *, fixed_gain=None, chunk=192, raw_history=False):
        n, _, t, v, m = prepared.shape
        xyz = self.flatten_xyz(prepared)
        history = self.flatten_xyz(raw) if raw_history else None
        neighbor_xyz, availability = neighbor_features(raw, self.adjacency, self.neighbors)
        neighbor_xyz = self.flatten_xyz(neighbor_xyz)
        availability = self.flatten_scalar(availability)
        observed = self.flatten_scalar(raw.ne(0).any(1))
        rows, starts, lengths = runs(xyz.ne(0).any(-1))
        result = xyz.clone()
        for block in range(0, len(rows), chunk):
            part = slice(block, block + chunk)
            sizes = lengths[part]
            offset = torch.arange(sizes.max().item(), device=xyz.device)
            cols = starts[part, None] + torch.minimum(offset, sizes[:, None]-1)
            indices = rows[part, None].expand_as(cols)
            ix = (indices, cols)
            prediction, _, _ = self(xyz[ix], neighbor_xyz[ix], availability[ix], observed[ix],
                                    sizes, fixed_gain=fixed_gain,
                                    history_xyz=None if history is None else history[ix])
            keep = offset < sizes[:, None]
            result[indices[keep], cols[keep]] = prediction[keep]
        return result.reshape(n, m, v, t, 3).permute(0, 4, 3, 2, 1).contiguous()
