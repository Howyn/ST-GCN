import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ntu60_eval import (PROTOCOLS, ROOT, Skeletons, checkpoint, fill_visible_mean,
                        group_in_time, hold_frames, perturb, read_xyz)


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
                if PROTOCOLS[name].get("fill") != "previous":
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

    def test_block_counts_and_empty_or_fully_masked_tracks(self):
        rng = np.random.default_rng(3)
        valid = rng.random((80, 25, 2)) > 0.1
        valid[:, 0, 1] = False
        mask = valid & (rng.random(valid.shape) < 0.2)
        mask[:, 1] = valid[:, 1]
        block = group_in_time(valid, mask, rng)
        self.assertFalse((block & ~valid).any())
        np.testing.assert_array_equal(mask.sum(0), block.sum(0))
        for j, m in np.ndindex(25, 2):
            ranks = np.flatnonzero(block[valid[:, j, m], j, m])
            self.assertTrue(np.all(np.diff(ranks) == 1))

    def test_block_protocols_match_random_counts(self):
        x = np.random.default_rng(4).uniform(1, 5, (3, 100, 25, 2)).astype(np.float32)
        x[:, 11] = 0
        x[:, :30, :, 1] = 0

        def changed(key):
            y = perturb(x, "sample", key, 2026)
            np.testing.assert_array_equal(y, perturb(x, "sample", key, 2026))
            return (x != y).any(axis=0)

        joint = changed("joint_block20")
        np.testing.assert_array_equal(joint.sum(0), changed("joint_mean20").sum(0))
        self.assertFalse(np.array_equal(joint, changed("joint_mean20")))
        frame = changed("frame_block20").any(axis=(1, 2))
        self.assertEqual(frame.sum(), changed("frame_hold20").any(axis=(1, 2)).sum())
        self.assertFalse(frame[11])
        ranks = np.flatnonzero(frame[x.any(axis=(0, 2, 3))])
        self.assertTrue(np.all(np.diff(ranks) == 1))

    def test_reject_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.pth"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                checkpoint(path)


if __name__ == "__main__":
    unittest.main()
