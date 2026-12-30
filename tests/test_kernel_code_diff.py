"""tools/dev/kernel_code_diff.py: kernels are matched across builds and compared by their code."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "dev"))
import kernel_code_diff as diff  # noqa: E402


def listing(name, *instructions):
    yield f"\t\tFunction : {name}"
    yield '\t.headerflags\t@"EF_CUDA_SM89"'
    for i, text in enumerate(instructions):
        yield f"        /*{16 * i:04x}*/                   {text} ;      /* 0x0000001{i}ff037 */"
        yield "                                              /* 0x000fe20000011600 */"


class KernelCodeDiff(unittest.TestCase):
    def test_a_builds_own_parts_leave_the_name(self):
        a = diff.stable_name("_ZN53_INTERNAL_5253358e_14_moe_gemm_q5_cu_623a1463_10759088"
                             "ninferno3ops6detail3moe12moe_soft_capEff")
        b = diff.stable_name("_ZN52_INTERNAL_0a1b2c3d_14_moe_gemm_q5_cu_6c922dd1_7853798"
                             "ninferno3ops6detail3moe12moe_soft_capEff")
        self.assertEqual(a, b)
        self.assertIn("moe_gemm_q5", a)
        self.assertIn("moe_soft_cap", a)
        self.assertEqual(diff.stable_name("_ZN8ninferno3ops4gemmILi5EEEv"),
                         "_ZN8ninferno3ops4gemmILi5EEEv")

    def test_files_stay_apart(self):
        name = "_ZN53_INTERNAL_5253358e_14_moe_gemm_{}_cu_623a1463_10759088ninferno1fEv"
        self.assertNotEqual(diff.stable_name(name.format("q5")), diff.stable_name(name.format("q6")))

    def test_compare(self):
        old = diff.kernels_of([*listing("same", "MOV R1, R2", "EXIT"),
                               *listing("linked", "MOV R1, c[0x4][0x10]", "EXIT"),
                               *listing("other", "MOV R1, R2", "EXIT"),
                               *listing("gone", "EXIT")])
        new = diff.kernels_of([*listing("other", "MOV R3, R2", "EXIT"),
                               *listing("linked", "MOV R1, c[0x4][0x28]", "EXIT"),
                               *listing("same", "MOV R1, R2", "EXIT"),
                               *listing("more", "EXIT")])
        self.assertEqual(diff.compare(old, new),
                         {"same": ["linked", "same"], "differ": ["other"], "gone": ["gone"],
                          "new": ["more"]})


if __name__ == "__main__":
    unittest.main()
