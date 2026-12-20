import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ntu60_eval import (PROTOCOLS, ROOT, Skeletons, checkpoint, fill_visible_mean,
                        hold_frames, perturb, read_xyz)


class TestNTU60(unittest.TestCase):
    def test_raw_reader_and_padding(self):
        original = runpy.run_path(str(ROOT / "tools/utils/ntu_read_skeleton.py"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "S001C001P003R001A001.skeleton"
            rows = ["3"]
            for bodies in [1, 0, 3]:
                rows.append(str(bodies))
                for i in range(bodies):
                    rows.extend(["0 " * 10, "25"])
                    rows.extend(f"{i + 1} {j} 2.1234567 0 0 0 0 0 0 0 0 2" for j in range(25))
            path.write_text("\n".join(rows))
            x = read_xyz(path)
            np.testing.assert_array_equal(x, original["read_xyz"](path).astype(np.float32))
            data, label = Skeletons([(path, 0)], list(PROTOCOLS), 2026)[0]
            self.assertEqual(label, 0)
            np.testing.assert_array_equal(data["clean"][:, :3], x)
            for padded in data.values():
                self.assertEqual(padded.shape, (3, 300, 25, 2))
                self.assertFalse(padded[:, 3:].any())
                self.assertFalse(padded[:, 1].any())
            for name, padded in data.items():
                # A held frame copies both body slots from the donor frame.
                if name != "frame_hold20":
                    self.assertFalse(padded[:, 0, :, 1].any())

    def test_masks_are_paired_and_deterministic(self):
        x = np.ones((3, 100, 25, 2), dtype=np.float32)
        for condition in ("gaussian", "joint", "frame"):
            a = perturb(x, "sample", condition, 2026)
            np.testing.assert_array_equal(a, perturb(x, "sample", condition, 2026))
            self.assertFalse(np.array_equal(a, perturb(x, "another", condition, 2026)))
            self.assertTrue(np.all(x == 1))
            if condition == "frame":
                np.testing.assert_array_equal(a, np.broadcast_to(a[:1, :, :1, :1], a.shape))
            elif condition == "joint":
                np.testing.assert_array_equal(a[0], a[1])
                np.testing.assert_array_equal(a[0], a[2])

    def test_visible_mean_excludes_hidden_joints_and_other_people(self):
        x = np.array([[[[1, 10], [3, 0], [99, 30], [0, 80]]]], dtype=np.float32)
        x = np.repeat(x, 3, axis=0)
        valid = x.any(axis=0)
        mask = np.array([[[False, True], [False, False], [True, False], [False, True]]])
        filled = fill_visible_mean(x, valid, mask)
        np.testing.assert_array_equal(filled[0, 0], [[1, 30], [3, 0], [2, 30], [0, 30]])
        self.assertFalse(fill_visible_mean(x, valid, valid).any())

    def test_hold_never_uses_hidden_frames(self):
        x = np.arange(1, 9, dtype=np.float32)[None, :, None, None]
        x = np.tile(x, (3, 1, 25, 2))
        x[:, 3] = 0  # naturally empty
        x[:, 2, :, 1] = 0
        present = x.any(axis=(0, 2, 3))
        mask = np.array([True, True, False, False, True, True, False, True])
        filled = hold_frames(x, present, mask)
        np.testing.assert_array_equal(filled, x[:, [2, 2, 2, 3, 2, 2, 6, 6]])
        self.assertFalse(hold_frames(x, present, present).any())
        np.testing.assert_array_equal(hold_frames(x, present, np.zeros_like(present)), x)

    def test_paired_protocols_keep_legacy_masks(self):
        x = np.random.default_rng(1).uniform(1, 5, (3, 100, 25, 2)).astype(np.float32)

        def run(key):
            return perturb(x, "sample", key, 2026)

        for kind in ("joint", "frame"):
            np.testing.assert_array_equal(run(kind), run(kind + "_zero20"))
        joint20 = (run("joint_zero20") == 0).all(axis=0)
        np.testing.assert_array_equal(joint20, (run("joint_mean20") != x).any(axis=0))
        joint10 = (run("joint_mean10") != x).any(axis=0)
        self.assertTrue(0 < joint10.sum() < joint20.sum())
        self.assertFalse((joint10 & ~joint20).any())
        frame20 = (run("frame_zero20") == 0).all(axis=(0, 2, 3))
        np.testing.assert_array_equal(frame20, (run("frame_hold20") != x).any(axis=(0, 2, 3)))

    def test_reject_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.pth"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                checkpoint(path)


if __name__ == "__main__":
    unittest.main()
