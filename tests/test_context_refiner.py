import unittest

import torch

from net.context_refiner import ContextRefiner, neighbor_features
from train_context_refiner import interpolate_local_zeros


class ContextRefinerTests(unittest.TestCase):
    @torch.no_grad()
    def test_interpolated_neighbor_cannot_return_target_to_reference(self):
        torch.manual_seed(8)
        net = ContextRefiner().eval()
        net.reference_head[-1].weight.normal_(0, 0.05)
        raw = torch.ones(1, 3, 7, 25, 1)
        raw[:, :, 2, 8, :] = 0
        changed = raw.clone()
        changed[:, :, 3, 8, :] = 3

        def reference(x):
            initialized = interpolate_local_zeros(x, x)
            spatial, availability = neighbor_features(x, net.adjacency, net.neighbors)
            track = lambda p: p[:, :, :, 8, 0].transpose(1, 2)
            _, ref, _ = net(track(initialized), track(spatial), availability[:, :, 8, 0],
                            x[:, :, :, 8, 0].ne(0).any(1), torch.tensor([7]), history_xyz=track(x))
            return ref[:, 3], initialized[:, :, 2, 8, 0]

        before, initial_before = reference(raw)
        after, initial_after = reference(changed)
        self.assertFalse(torch.equal(initial_before, initial_after))
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    @torch.no_grad()
    def test_same_time_candidate_cannot_enter_its_reference(self):
        torch.manual_seed(7)
        net = ContextRefiner().eval()
        # Make the test sensitive to changes in all three reference pathways.
        net.reference_head[-1].weight.normal_(0, 0.05)
        raw = torch.rand(2, 3, 8, 25, 2) + 1
        modified = raw.clone()
        modified[:, :, 3, 8, 0] += 0.5

        def reference(x):
            spatial, available = neighbor_features(x, net.adjacency, net.neighbors)
            candidate = x[:, :, :, 8, 0].transpose(1, 2)
            neighbors = spatial[:, :, :, 8, 0].transpose(1, 2)
            lengths = torch.tensor([8, 6])
            _, estimate, _ = net(candidate, neighbors, available[:, :, 8, 0],
                                 torch.ones(2, 8), lengths)
            return estimate

        before = reference(raw)
        after = reference(modified)
        torch.testing.assert_close(before[:, 3], after[:, 3], rtol=0, atol=0)
        self.assertFalse(torch.equal(before[:, 2], after[:, 2]))

    def test_interpolation_keeps_unobserved_people_and_respects_gaps(self):
        raw = torch.zeros(1, 3, 8, 25, 2)
        raw[:, :, :5, 1, 0] = 1
        raw[:, :, 6:, 1, 0] = 1
        raw[:, :, 0, 0, 0] = 1
        raw[:, :, 4, 0, 0] = 5
        raw[:, :, 7, 0, 0] = 20
        prepared = raw.clone()
        prepared[:, :, 2, 0, 0] = 9
        result = interpolate_local_zeros(raw, prepared)
        torch.testing.assert_close(result[:, :, 2, 0, 0], torch.full((1, 3), 3.))
        torch.testing.assert_close(result[:, :, 6, 0, 0], torch.full((1, 3), 20.))
        self.assertFalse(result[:, :, 5].any())
        self.assertFalse(result[..., 1].any())
