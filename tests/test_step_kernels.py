#!/usr/bin/env python3
"""tools/bench/step_kernels.py: the steps of a capture and the time their matrices run."""
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import step_kernels


def capture(path, starts, pairs=60):
    """Steps at `starts` (us): the embedding, then `pairs` of a 10 us matrix and a 3 us norm that
    begins 1 us before the matrix ends; a companion beside them all."""
    kernels = []
    for start in starts:
        at = start * 1000
        kernels.append((at, at + 2000, "embed_gather_kernel(int)"))
        kernels.append((at, at + 900_000, "weight_walk_kernel(int)"))
        at += 2000
        for _ in range(pairs):
            kernels.append((at, at + 10_000, "generic::ring::ring_kernel<Q6K>(int)"))
            kernels.append((at + 9000, at + 12_000, "rmsnorm_kernel(int)"))
            at += 12_000
    names = sorted({k[2] for k in kernels})
    with sqlite3.connect(path) as db:
        db.execute("create table StringIds (id integer, value text)")
        db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, demangledName int)")
        db.executemany("insert into StringIds values (?, ?)", list(enumerate(names)))
        db.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, ?)",
                       [(a, b, names.index(n)) for a, b, n in kernels])
    db.close()


class StepKernelsTest(unittest.TestCase):
    def read(self, starts, **kwargs):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "step.sqlite")
            capture(path, starts, **kwargs)
            return step_kernels.steps(step_kernels.kernels(path))

    def test_a_step_is_parted_by_the_pause_after_it(self):
        steps = self.read([i * 1000 for i in range(8)])
        self.assertEqual([len(s) for s in steps], [121] * 8)
        self.assertEqual(step_kernels.split(step_kernels.median_step(steps)),
                         {"step_ms": 0.722, "matrices_ms": 0.6, "matrices": 60, "beside": 61})

    def test_steps_that_follow_at_once_begin_at_their_embedding(self):
        steps = self.read([i * 723 for i in range(8)])
        self.assertEqual([len(s) for s in steps], [121] * 7)  # the last has no step after it
        self.assertEqual(step_kernels.split(steps[0])["step_ms"], 0.722)

    def test_matrices_that_overlap_count_once(self):
        step = [(0, 10_000, "r8_kernel"), (4000, 12_000, "moe_gemm_kernel"), (12_000, 15_000, "norm")]
        self.assertEqual(step_kernels.split(step),
                         {"step_ms": 0.015, "matrices_ms": 0.012, "matrices": 2, "beside": 1})

    def test_a_quantizer_of_activations_is_no_matrix(self):
        self.assertFalse(step_kernels.is_matrix("ggml_mmq::detail::vec_quantize_kernel(int)"))
        self.assertTrue(step_kernels.is_matrix("ggml_mmq::detail::vec_kernel<23, 1>(int)"))

    def test_a_capture_without_steps_is_refused(self):
        with self.assertRaises(SystemExit):
            self.read([0], pairs=3)


if __name__ == "__main__":
    unittest.main()
