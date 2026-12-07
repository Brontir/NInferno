import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import perf_refresh  # noqa: E402


def rows(*names):
    return [{"machine": {"gpu_name": n}} for n in names]


class GpuName(unittest.TestCase):
    ROWS = rows("NVIDIA GeForce RTX 4070 Ti", "NVIDIA GeForce RTX 4070 Ti SUPER", "NVIDIA GeForce RTX 5090")

    def test_a_unique_part_names_its_gpu(self):
        self.assertEqual(perf_refresh.gpu_name(self.ROWS, "RTX 5090"), "NVIDIA GeForce RTX 5090")
        self.assertEqual(perf_refresh.gpu_name(self.ROWS, "4070 Ti SUPER"), "NVIDIA GeForce RTX 4070 Ti SUPER")

    def test_the_full_name_wins_over_a_longer_one(self):
        self.assertEqual(perf_refresh.gpu_name(self.ROWS, "NVIDIA GeForce RTX 4070 Ti"),
                         "NVIDIA GeForce RTX 4070 Ti")

    def test_a_part_of_two_names_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            perf_refresh.gpu_name(self.ROWS, "RTX 4070 Ti")
        self.assertIn("several GPUs", str(e.exception.code))

    def test_an_unknown_gpu_names_none(self):
        self.assertIsNone(perf_refresh.gpu_name(self.ROWS, "RTX 9999"))


if __name__ == "__main__":
    unittest.main()
