import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ntu60_eval import ROOT, Skeletons, checkpoint, perturb, read_xyz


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
            data, label = Skeletons([(path, 0)], ["clean", "gaussian", "joint", "frame"], 2026)[0]
            self.assertEqual(label, 0)
            np.testing.assert_array_equal(data["clean"][:, :3], x)
            for padded in data.values():
                self.assertEqual(padded.shape, (3, 300, 25, 2))
                self.assertFalse(padded[:, 3:].any())
                self.assertFalse(padded[:, 1].any())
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

    def test_reject_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.pth"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                checkpoint(path)


if __name__ == "__main__":
    unittest.main()
