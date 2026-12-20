"""Shared bidirectional Mamba-1 for offline XYZ trajectory refinement."""
import torch
from torch import nn
from torch.nn import functional as F

from net.mamba_probe import Mamba1


def tracks(x):
    # N,C,T,V,M -> (N*M*V),T,C. No clean input or injected mask is needed.
    pts = x.permute(0, 4, 3, 2, 1)
    valid = pts.ne(0).any(-1)
    center = pts.sum(2, keepdim=True) / valid.sum(2, keepdim=True).clamp_min(1).unsqueeze(-1)
    return pts.flatten(0, 2), (pts - center).flatten(0, 2), valid.flatten(0, 2)


def runs(valid):
    """Index contiguous nonzero observations, never joining different slots or gaps."""
    edges = F.pad(valid.to(torch.int8), (1, 1)).diff(dim=1)
    rows, starts = torch.where(edges == 1)
    ends = torch.where(edges == -1)[1]
    return rows, starts, ends - starts


class PoseRefiner(nn.Module):
    """One set of weights for either direction and every joint/body slot."""
    def __init__(self, reset=False, *, mixer_factory=None):
        super().__init__()
        self.embed = nn.Linear(6, 32)
        self.mixer = (Mamba1(width=32, states=8, kernel=4, expand=1, reset=reset)
                      if mixer_factory is None else mixer_factory())
        self.head = nn.Linear(32, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, xyz, relative, lengths):
        """Predict corrections in metres for right-padded, contiguous tracks."""
        time = torch.arange(xyz.size(1), device=xyz.device)
        active = time < lengths[:, None]
        reverse = (lengths[:, None] - 1 - time).clamp_min(0)

        def both_directions(tensor):
            rev = tensor.gather(1, reverse[..., None].expand_as(tensor))
            return torch.cat((tensor, rev), 0)

        pts = both_directions(xyz)
        # Scale typical 30 cm offsets and 2 cm inter-frame changes to order one.
        motion = F.pad(pts.diff(dim=1), (0, 0, 1, 0))
        # Limit extreme jumps at occlusion boundaries or tracker slot switches.
        features = torch.cat((both_directions(relative) / 0.30, motion / 0.02), -1).clamp(-10, 10)
        forward, backward = self.mixer(self.embed(features)).chunk(2, dim=0)
        aligned = backward.gather(1, reverse[..., None].expand_as(backward))
        correction = self.head((forward + aligned) * 0.5)
        return 0.1 * correction * active.unsqueeze(-1)

    def refine(self, x):
        n, c, t, v, m = x.shape
        xyz, relative, valid = tracks(x)
        rows, starts, lengths = runs(valid)
        result = xyz.clone()
        # Limit the temporary state tensors on a 12 GB GPU.
        for i in range(0, len(rows), 384):
            batch = slice(i, i + 384)
            sizes = lengths[batch]
            offset = torch.arange(sizes.max().item(), device=x.device)
            col = starts[batch, None] + torch.minimum(offset, sizes[:, None] - 1)
            row = rows[batch, None].expand_as(col)
            points = xyz[row, col]
            delta = self(points, relative[row, col], sizes)
            keep = offset < sizes[:, None]
            result[row[keep], col[keep]] = (points + delta)[keep]
        return result.reshape(n, m, v, t, c).permute(0, 4, 3, 2, 1).contiguous()
