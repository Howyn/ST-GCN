import unittest

import torch
from torch.nn import functional as F

from net.mamba_probe import Mamba1, TemporalAdapter, classify, frozen_features
from net.st_gcn import Model


class MambaProbeTests(unittest.TestCase):
    def test_block7_taps_before_second_downsampling_and_preserves_base(self):
        model = Model(3, 60, dict(layout="ntu-rgb+d", strategy="spatial"), True).eval()
        x = torch.randn(1, 3, 32, 25, 2)
        x[:, :, 9:] = 0
        x[..., 1] = 0
        tapped = []
        hook = model.st_gcn_networks[6].register_forward_hook(
            lambda module, inputs, output: tapped.append(output[0].mean(-1)))
        pooled, tokens, valid = frozen_features(model, x, block=7)
        hook.remove()
        self.assertEqual(tokens.shape, (1, 2, 16, 128))
        self.assertEqual(valid.sum().item(), 5)
        torch.testing.assert_close(tokens[0], tapped[0].transpose(1, 2))
        baseline, last, _ = frozen_features(model, x)
        self.assertEqual(last.shape, (1, 2, 8, 256))
        torch.testing.assert_close(baseline, pooled, rtol=0, atol=0)
        for reset in (True, False):
            head = TemporalAdapter(reset=reset, block=7)
            pred = head(pooled, tokens, valid)
            torch.testing.assert_close(pred, baseline, rtol=0, atol=0)
            pred.sum().backward()
            self.assertGreater(head.up.weight.grad.abs().sum().item(), 0)

    def test_mamba_matches_stepwise_equations(self):
        torch.manual_seed(42)
        layer = Mamba1(width=8, states=4).double()
        x = torch.randn(2, 11, 8, dtype=torch.float64)
        # Independent time-step reference with an explicit causal convolution window.
        buf = x.new_zeros(2, 16, 4)
        state = x.new_zeros(2, 16, 4)
        ys = []
        for token in x.unbind(1):
            u, gate = layer.in_proj(token).chunk(2, -1)
            buf = torch.cat((buf[..., 1:], u.unsqueeze(-1)), -1)
            u = F.silu((buf * layer.conv1d.weight[:, 0]).sum(-1) + layer.conv1d.bias)
            low, b, c = layer.x_proj(u).split([1, 4, 4], dim=-1)
            dt = F.softplus(layer.dt_proj(low))
            a = torch.exp(torch.einsum("bh,hn->bhn", dt, -layer.A_log.exp()))
            state = a * state + torch.einsum("bh,bn,bh->bhn", dt, b, u)
            y = torch.einsum("bhn,bn->bh", state, c) + layer.D * u
            ys.append(layer.out_proj(y * F.silu(gate)))
        torch.testing.assert_close(layer(x), torch.stack(ys, 1))

    def test_reset_removes_history_beyond_local_kernel(self):
        torch.manual_seed(17)
        full = Mamba1()
        reset = Mamba1(reset=True)
        reset.load_state_dict(full.state_dict())
        x = torch.randn(2, 9, 64)
        y = x.clone()
        y[:, :4] += 5
        torch.testing.assert_close(reset(x)[:, -1], reset(y)[:, -1])
        self.assertGreater((full(x)[:, -1] - full(y)[:, -1]).abs().max().item(), 1e-7)
        torch.testing.assert_close(full(x)[:, 0], reset(x)[:, 0])

    def test_initial_predictions_and_training_gradients(self):
        model = Model(3, 60, dict(layout="ntu-rgb+d", strategy="spatial"), True)
        model.eval().requires_grad_(False)
        x = torch.randn(2, 3, 32, 25, 2)
        x[:, :, 16:] = 0
        x[..., 1] = 0
        pooled, tokens, valid = frozen_features(model, x)
        self.assertEqual(valid.sum().item(), 8)
        head = TemporalAdapter()
        out = classify(model, head(pooled, tokens, valid))
        torch.testing.assert_close(out, model(x), rtol=0, atol=0)
        optimizer = torch.optim.AdamW(head.parameters())
        for _ in range(2):
            optimizer.zero_grad()
            scores = classify(model, head(pooled, tokens, valid))
            F.cross_entropy(scores, torch.tensor([3, 4])).backward()
            optimizer.step()
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertGreater(head.mixer.A_log.grad.abs().sum().item(), 0)
        head.eval()
        changed = tokens.masked_fill(~valid.unsqueeze(-1), 123)
        torch.testing.assert_close(head(pooled, tokens, valid), head(pooled, changed, valid))


if __name__ == "__main__":
    unittest.main()
