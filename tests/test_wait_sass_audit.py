"""tools/wait_sass_audit.py on pieces of SASS: the loop nvcc 13.4 makes of a strong load, what it
leaves of a weak one, and the shapes in between that must not be taken for either."""

from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import pdl_sass_audit  # noqa: E402
import wait_sass_audit  # noqa: E402

RING = wait_sass_audit.Wait("x.cu", re.compile("ring_kernel"),
                            re.compile(r"LDG(?=\S*\.128)(?=\S*\.STRONG)"), True, 80)


def loads(code: str) -> tuple[int, int]:
    """(loads of the parts, how many wait) of instructions one after another, 0x10 apart."""
    text = "Function : ring_kernel\n" + "".join(
        f"        /*{16 * i:04x}*/ {line.strip()} ;\n" for i, line in enumerate(code.split(";")))
    return wait_sass_audit.audit_kernel(pdl_sass_audit.parse(text)["ring_kernel"], RING)


class WaitAuditTest(unittest.TestCase):
    def test_a_loop_over_the_load_waits(self):
        self.assertEqual(loads("""LDG.E.128.STRONG.GPU R16, [R20.64];
            ISETP.EQ.AND P1, PT, R16, -0x1, PT; ISETP.EQ.OR P1, PT, R17, -0x1, P1;
            ISETP.EQ.AND P2, PT, R18, -0x1, PT; ISETP.EQ.OR P2, PT, R19, -0x1, P2;
            PLOP3.LUT P1, PT, P1, P2, PT, 0xa8, 0x0; @P1 BRA 0x0;
            FADD R29, R29, R16; EXIT"""), (1, 1))

    def test_one_look_in_the_loop_over_the_shares_does_not(self):
        # What nvcc leaves of the weak load: the loop that is left counts the CTAs.
        self.assertEqual(loads("""LDG.E.128.STRONG.GPU R16, [R20.64]; IADD3 R24, R24, 0x1, RZ;
            ISETP.GE.AND P1, PT, R24, c[0x0][0xc], PT; FADD R29, R29, R16; FADD R28, R28, R17;
            @!P1 BRA 0x0; EXIT"""), (1, 0))

    def test_the_uniform_branch_of_turing(self):
        self.assertEqual(loads("""LDG.E.128.STRONG.GPU R32, [R36];
            ISETP.NE.AND P3, PT, R33, -0x1, PT; ISETP.EQ.OR P3, PT, R32, -0x1, !P3;
            @!P3 BRA 0x90; VOTE.ANY R32, PT, PT; YIELD; VOTEU.ANY UR8, UPT, PT;
            LOP3.LUT P3, RZ, R32, UR8, RZ, 0xc, !PT; @!P3 BRA.U 0x0; EXIT"""), (1, 1))

    def test_a_branch_of_the_epilogue_is_no_wait(self):
        # An activation function branches on the sum, inside the loop over the units.
        self.assertEqual(loads("""LDG.E.128.STRONG.GPU R16, [R20.64]; FADD R29, R29, R16;
            FSETP.GEU.AND P0, PT, R29, RZ, PT; @P0 BRA 0x50; FMUL R29, R29, R29;
            STG.E.U16 [R40.64], R29; ISETP.NE.AND P1, PT, R24, R25, PT; @P1 BRA 0x0; EXIT"""),
                         (1, 0))

    def test_a_register_used_again_is_another_value(self):
        self.assertEqual(loads("""LDG.E.128.STRONG.GPU R16, [R20.64]; FADD R29, R29, R16;
            MOV R16, R24; ISETP.NE.AND P1, PT, R16, R25, PT; @P1 BRA 0x0; EXIT"""), (1, 0))

    def test_a_peeled_first_look_waits_with_the_loop(self):
        self.assertEqual(loads("""LDG.E.128.STRONG.GPU R16, [R20.64];
            ISETP.EQ.AND P1, PT, R16, -0x1, PT; @!P1 BRA 0x60; LDG.E.128.STRONG.GPU R16, [R20.64];
            ISETP.EQ.AND P1, PT, R16, -0x1, PT; @P1 BRA 0x30; EXIT"""), (2, 2))

    def test_the_waits_file(self):
        path = Path(wait_sass_audit.__file__).with_name("cta_waits.txt")
        root = path.parents[1] / "src"
        waits = wait_sass_audit.read_waits(path)
        self.assertTrue(any(w.kernel.search("ring::ring_kernel<Q>") and w.each for w in waits))
        self.assertEqual([w.source for w in waits if not (root / w.source).is_file()], [])


if __name__ == "__main__":
    unittest.main()
