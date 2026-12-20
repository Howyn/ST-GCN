import unittest

import numpy as np

from diagnose_joint_fill import AUDIT, VIEWS, diagnostic_views, normalize_local_zeros, summarize
from ntu60_eval import perturb


class JointFillDiagnosticTests(unittest.TestCase):
    def test_normalization_uses_only_visible_same_frame_same_person(self):
        x = np.zeros((3, 3, 25, 2), dtype=np.float32)
        x[:, 0, 2, 0] = [1, 3, 5]
        x[:, 0, 3, 0] = [3, 5, 7]
        result, mask = normalize_local_zeros(x)
        np.testing.assert_array_equal(result[:, 0, 0, 0], [2, 4, 6])
        np.testing.assert_array_equal(result[:, 0, 2:4, 0], x[:, 0, 2:4, 0])
        self.assertFalse(mask[1:].any())
        self.assertFalse(result[..., 1].any())
        self.assertFalse(result[:, 1:].any())

    def test_jitter_reuses_original_masks_and_gaussian_draw(self):
        x = np.random.default_rng(13).uniform(0.5, 1, (3, 40, 25, 2)).astype(np.float32)
        x[:, :, :, 1] = 0
        x[:, 0, 0, 0] = 0
        name = "S001C001P013R001A001"
        data, audit = diagnostic_views(x, name, 2026)
        repeated, _ = diagnostic_views(x, name, 2026)
        np.testing.assert_array_equal(data, repeated)
        self.assertFalse(data[:, :, 40:].any())
        mask = x.any(0) & ~data[0, :, :40].any(0)
        self.assertEqual(audit[AUDIT.index("masked_joints")], mask.sum())
        np.testing.assert_array_equal(data[2, :, :40], perturb(x, name, "joint_block20", 2026))
        for jitter in data[3:, :, :40]:
            np.testing.assert_array_equal(jitter[:, ~mask], data[2, :, :40][:, ~mask])
        np.testing.assert_allclose(data[5]-data[2], (data[3]-data[2])*5, atol=2e-7)

    def test_gain_is_measured_against_the_same_input(self):
        p = {view: {"frozen": [0, 3], "a": [0, 1]} for view in VIEWS}
        p[VIEWS[1]]["ab"] = [0, 3]
        p["mean_2mm"] = {"frozen": [3, 3], "a": [0, 3]}
        s = summarize(p, np.array([0, 1]))
        self.assertEqual(s["zero_representation"][VIEWS[0]]["a_minus_frozen"]["delta_pp"], 50)
        self.assertEqual(s["jitter_sensitivity"][1]["a_gain_change_vs_0mm_pp"], 0)
