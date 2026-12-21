import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from net.mamba_probe import Mamba1
from net.online_st_gcn import OnlineSTGCN, PartMixer, center_observed_joints
import online_ntu60
from online_ntu60 import CONDITIONS, VARIANTS, collate, corrupt, endpoints, state_bytes


class OnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(3)
        self.clip = torch.randn(2, 3, 23, 25, 2)
        self.clip[:, :, :2] = 0
        self.clip[:, :, 6:10] = 0
        self.clip[0, :, :, :, 1] = 0
        self.clip[:, :, 13:17, 2] = 0

    def model(self, variant):
        return OnlineSTGCN(variant, dropout=0, channels=(8, 16, 32), num_class=5)

    def assert_close(self, actual, expected):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    def test_mamba_streaming_matches_existing_api(self):
        tokens = torch.randn(4, 11, 16)
        for reset in (False, True):
            for kernel in (1, 4):
                with self.subTest(reset=reset, kernel=kernel), torch.inference_mode():
                    mixer = Mamba1(width=16, states=4, kernel=kernel, expand=1, reset=reset)
                    whole = mixer(tokens)
                    state = None
                    pieces = []
                    for chunk in tokens.split((1, 3, 2, 5), dim=1):
                        out, state = mixer(chunk, state=state, return_state=True)
                        pieces.append(out)
                    self.assert_close(torch.cat(pieces, dim=1), whole)

    def test_prefix_invariant_in_train_and_eval(self):
        changed = self.clip.clone()
        changed[:, :, 11:] = 8 * torch.randn_like(changed[:, :, 11:])
        for variant in VARIANTS:
            for training in (False, True):
                with self.subTest(variant=variant, training=training), torch.no_grad():
                    net = self.model(variant).train(training)
                    scores = net(self.clip)
                    self.assert_close(net(changed)[:, :11], scores[:, :11])
                    self.assert_close(net(self.clip[:, :, :11]), scores[:, :11])
                    self.assertGreater((net(changed)[:, 12:] - scores[:, 12:]).abs().max().item(), 1e-4)

    def test_whole_chunk_and_frame_updates(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant), torch.inference_mode():
                net = self.model(variant).eval()
                expected = net(self.clip)
                for layout in ((23,), (1, 2, 5, 3, 1, 8, 3), (1,) * 23):
                    state = None
                    all_logits = []
                    sizes = set()
                    for part in self.clip.split(layout, dim=2):
                        logits, state = net.stream(part, state)
                        all_logits.append(logits)
                        sizes.add(state_bytes(state))
                    self.assert_close(torch.cat(all_logits, dim=1), expected)
                    self.assertEqual(state.frames, 23)
                    self.assertEqual(len(sizes), 1)
                for t in range(1, self.clip.size(2)):
                    if t % net.output_stride:
                        torch.testing.assert_close(expected[:, t], expected[:, t - 1], atol=0, rtol=0)

    def test_interleaved_streams_and_reset(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant), torch.inference_mode():
                net = self.model(variant).eval()
                a, b = self.clip.split(1)
                _, a_state = net.stream(a[:, :, :7])
                _, b_state = net.stream(b[:, :, :10])
                a_out, _ = net.stream(a[:, :, 7:], a_state)
                b_out, _ = net.stream(b[:, :, 10:], b_state)
                self.assert_close(a_out, net(a)[:, 7:])
                self.assert_close(b_out, net(b)[:, 10:])
                self.assert_close(net.stream(b, None)[0], net(b))
                self.assert_close(net.stream(a[:, :, 7:], a_state)[0], a_out)

    def test_classification_loss_trains_spatial_temporal_and_later_blocks(self):
        net = self.model("mamba")
        logits = net(self.clip)[:, -1]
        F.cross_entropy(logits, torch.tensor([0, 1])).backward()
        for parameter in (net.blocks[0].gcn.conv.weight, net.blocks[6].gcn.conv.weight,
                          net.blocks[6].temporal.mixer.A_log, net.blocks[8].gcn.conv.weight,
                          net.classifier.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_residual_operators_keep_and_train_the_original_convolution(self):
        models = [self.model(variant) for variant in ("conv_residual", "mamba_residual", "conv_parts", "mamba_parts")]
        sizes = [sum(p.numel() for p in model.blocks[6].branch.parameters()) for model in models]
        self.assertEqual(sizes[1] - sizes[0], 64)
        self.assertEqual(sizes[:2], sizes[2:])
        for model in models:
            block = model.blocks[6]
            F.cross_entropy(model(self.clip)[:, -1], torch.tensor([0, 1])).backward()
            for parameter in (block.temporal.weight, block.branch.project.weight):
                self.assertTrue(parameter.grad.isfinite().all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)
            if isinstance(block.branch.mixer, Mamba1):
                self.assertGreater(block.branch.mixer.A_log.grad.abs().sum().item(), 0)

    def test_part_pool_ignores_missing_joints_and_keeps_global_context(self):
        branch = PartMixer(1, "conv")
        features = torch.full((1, 1, 2, 25), 1000.)
        observed = torch.zeros((1, 2, 25), dtype=torch.bool)
        features[0, 0, 0, [0, 4, 8]] = torch.tensor([2., 4., 9.])
        observed[0, 0, [0, 4, 8]] = True
        self.assert_close(branch.pool(features, observed),
                          torch.tensor([[[[2., 4., 9., 0., 0., 5.], [0., 0., 0., 0., 0., 0.]]]]))

    def test_corruption_and_padding_are_prefix_safe(self):
        x = self.clip[0].numpy()
        for condition in CONDITIONS:
            noisy = corrupt(x, condition, 17)
            self.assertEqual(noisy.dtype, np.float32)
            np.testing.assert_array_equal(noisy[:, :11], corrupt(x[:, :11], condition, 17))
            np.testing.assert_array_equal(noisy[:, :2], x[:, :2])
        (batch,), _, lengths = collate([([self.clip[0, :, :11]], 0, 11), ([self.clip[1]], 1, 23)])
        model = self.model("conv").eval()
        with torch.no_grad():
            self.assert_close(model(batch)[0, :11], model(batch[:1, :, :11])[0])
        self.assertEqual(endpoints(lengths)["full"].tolist(), [10, 22])
        self.assertEqual(endpoints(lengths)["observed_25pct"].tolist(), [2, 5])
        self.assertEqual(endpoints(lengths)["frame_16"].tolist(), [15, 15])

    def test_centered_coordinates_preserve_pose_and_missing_observations(self):
        observed = self.clip.ne(0).any(dim=1, keepdim=True)
        shifted = (self.clip + self.clip.new_tensor([4, -2, 3]).view(1, 3, 1, 1, 1))
        centered = center_observed_joints(self.clip)
        self.assert_close(center_observed_joints(shifted.masked_fill(~observed, 0)), centered)
        self.assertEqual(centered.masked_select(~observed).count_nonzero().item(), 0)
        self.assert_close(centered.sum(dim=3), torch.zeros_like(centered.sum(dim=3)))
        self.assert_close(centered[:, :, 2, 0] - centered[:, :, 2, 1],
                          self.clip[:, :, 2, 0] - self.clip[:, :, 2, 1])

    def test_centered_inputs_use_only_current_and_historical_frames(self):
        for variant in ("conv", "mamba"):
            with self.subTest(variant=variant), torch.inference_mode():
                net = OnlineSTGCN(variant, dropout=0, channels=(8, 16, 32), coordinates="centered").eval()
                expected = net(self.clip)
                changed = self.clip.clone()
                changed[:, :, 11:] *= -2
                self.assert_close(net(changed)[:, :11], expected[:, :11])
                state = None
                scores = []
                for chunk in self.clip.split((3, 6, 1, 13), dim=2):
                    update, state = net.stream(chunk, state)
                    scores.append(update)
                self.assert_close(torch.cat(scores, dim=1), expected)

    def test_development_retry_preserves_manifest_and_finished_weights(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(run=Path(directory), variants=["conv"], device="cpu")
            protocol = {"commit": "fixture", "coordinates": "centered"}
            model = OnlineSTGCN("conv", coordinates="centered")
            with patch.object(online_ntu60, "train_model", side_effect=RuntimeError("interrupted training")):
                with online_ntu60.development_lock(args.run):
                    with self.assertRaisesRegex(RuntimeError, "interrupted training"):
                        online_ntu60.run_development(args, protocol, [], [])
            self.assertTrue((args.run / "protocol.json").is_file())
            self.assertFalse((args.run / "conv.pt").exists())
            with patch.object(online_ntu60, "train_model", return_value=model) as train, \
                    patch.object(online_ntu60, "evaluate", side_effect=RuntimeError("interrupted")):
                with online_ntu60.development_lock(args.run):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        online_ntu60.run_development(args, protocol, [], [])
                train.assert_called_once()
            checkpoint = args.run / "conv.pt"
            digest = online_ntu60.sha256(checkpoint)
            self.assertFalse((args.run / "conv_dev.json").exists())
            with patch.object(online_ntu60, "train_model") as train, \
                    patch.object(online_ntu60, "evaluate", return_value={"metrics": {}}) as evaluate, \
                    patch.object(online_ntu60, "benchmark", return_value={}):
                with online_ntu60.development_lock(args.run):
                    online_ntu60.run_development(args, protocol, [], [])
                    online_ntu60.run_development(args, protocol, [], [])
                    with self.assertRaisesRegex(ValueError, "protocol or code differs"):
                        online_ntu60.run_development(args, {**protocol, "commit": "other"}, [], [])
                train.assert_not_called()
                evaluate.assert_called_once()
            self.assertEqual(digest, online_ntu60.sha256(checkpoint))

    def test_paired_development_uses_same_eligible_samples(self):
        dev = [(Path(str(i)), i) for i in range(4)]
        conv = {"predictions": {c: {"frame_32": [0, 0, 0, -1], "full": [0, 0, 0, 3]} for c in CONDITIONS}}
        mamba = {"predictions": {c: {"frame_32": [1, 1, 2, -1], "full": [1, 1, 2, 3]} for c in CONDITIONS}}
        report = online_ntu60.compare_development(conv, mamba, dev, CONDITIONS)
        point = report["frame_32"]["by_condition"]["clean"]
        self.assertEqual((point["total"], point["mamba_only_correct"], point["conv_only_correct"]), (3, 2, 1))
        self.assertAlmostEqual(report["frame_32"]["corrupted_macro_delta_pp"], 100 / 3)
        self.assertEqual(report["full"]["corrupted_macro_delta_pp"], 25)
        mamba["predictions"]["clean"]["frame_32"][-1] = 3
        with self.assertRaisesRegex(ValueError, "sample alignment"):
            online_ntu60.compare_development(conv, mamba, dev, CONDITIONS)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_default_width_stream_and_training_step(self):
        clip = self.clip[:1].to("cuda")
        modes = [(variant, "legacy") for variant in ("conv", "mamba", "gru")]
        modes += [(variant, "centered") for variant in VARIANTS]
        for variant, coordinates in modes:
            with self.subTest(variant=variant, coordinates=coordinates), torch.backends.cudnn.flags(allow_tf32=False):
                model = OnlineSTGCN(variant, coordinates=coordinates).cuda().eval()
                with torch.inference_mode():
                    expected = model(clip)
                    state = None
                    scores = []
                    for chunk in clip.split((1, 6, 1, 15), dim=2):
                        update, state = model.stream(chunk, state)
                        scores.append(update)
                    torch.testing.assert_close(torch.cat(scores, dim=1), expected, atol=2e-4, rtol=2e-4)
                model.train()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                    loss = F.cross_entropy(model(clip)[:, -1], torch.tensor([0], device="cuda"))
                loss.backward()
                for parameter in model.blocks[6].temporal.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(parameter.grad.isfinite().all())


if __name__ == "__main__":
    unittest.main()
