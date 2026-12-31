"""tools/kernel_facts/frame_reads.py: the families' file and the lists kept beside it parse, a
family names its kernels and what their hot loop runs through, the loop's iteration is found in a
small SASS text shaped like a ring tile's (a loop of one MMA before it, the unit loop with the own
quantizer's part and the tile's close as branches), and the check's and the update's verdicts.
No GPU, no CUDA toolkit."""

import argparse
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "kernel_facts"))
import frame_reads as fr  # noqa: E402

HIGH_WORD = 0x000FE40000000F00
RING = ("_ZN8ninferno3ops6detail7generic4ring11ring_kernelINS3_4Q45KILi4EEELi64ELi128ELi1ELi2E"
        "{direct}ENS3_8CallArgsI{gated}EEEEEvT5_NS3_10ActivationENS2_8RingGridE")
LAUNCH = RING.format(direct="Lb0", gated="Lb0")
OWN = RING.format(direct="Lb1", gated="Lb1")
LAUNCH_KEY = ("ring", "Q45K4 128x1 64 columns 16 bits launch plain")
OWN_KEY = ("ring", "Q45K4 128x1 64 columns 16 bits own gated")

# A loop of one MMA and three reads of the frame first, which is not the hot one; then the unit
# loop, 0x100 .. 0x210: a copy of the weight, a read, an MMA, the own quantizer's part (a branch
# skips it: FMNMX, a read and a write), an MMA, the tile's close (a branch skips it: three reads),
# a write.
UNIT_LOOP = [
    (0x000, "MOV R1, c[0x0][0x28] ;"),
    (0x010, "S2R R0, SR_TID.X ;"),
    (0x020, "LDL R30, [R1+0x40] ;"),
    (0x030, "LDL R31, [R1+0x48] ;"),
    (0x040, "LDL R29, [R1+0x50] ;"),
    (0x050, "IMMA.16832.S8.S8 R44, R30, R31, R44 ;"),
    (0x060, "IADD3 R9, R9, 0x1, RZ ;"),
    (0x070, "ISETP.LT.AND P3, PT, R9, R11, PT ;"),
    (0x080, "@P3 BRA 0x20 ;"),
    (0x100, "ISETP.GE.AND P1, PT, R10, R11, PT ;"),
    (0x110, "LDGSTS.E.BYPASS.128 [R6], desc[UR8][R2.64] ;"),
    (0x120, "LDL R20, [R1+0x8] ;"),
    (0x130, "IMMA.16832.S8.S8 R32, R24, R16, R32 ;"),
    (0x140, "@P1 BRA 0x180 ;"),
    (0x150, "FMNMX R40, R41, R42, !PT ;"),
    (0x160, "LDL R21, [R1+0x10] ;"),
    (0x170, "STL [R1+0x18], R21 ;"),
    (0x180, "IMMA.16832.S8.S8 R36, R24, R18, R36 ;"),
    (0x190, "ISETP.GE.AND P2, PT, R12, R13, PT ;"),
    (0x1a0, "@P2 BRA 0x1e0 ;"),
    (0x1b0, "LDL R22, [R1+0x20] ;"),
    (0x1c0, "LDL R23, [R1+0x28] ;"),
    (0x1d0, "LDL R25, [R1+0x30] ;"),
    (0x1e0, "STL [R1+0x38], R20 ;"),
    (0x1f0, "IADD3 R10, R10, 0x1, RZ ;"),
    (0x200, "ISETP.LT.AND P0, PT, R10, R11, PT ;"),
    (0x210, "@P0 BRA 0x100 ;"),
    (0x220, "EXIT ;"),
]
NO_LOOP = [(0x000, "MOV R1, c[0x0][0x28] ;"), (0x010, "LDL R20, [R1+0x8] ;"), (0x020, "EXIT ;")]


def sass(functions):
    """`cuobjdump -sass` text of (mangled name, [(offset, text)]) functions."""
    out = ["\tcode for sm_89"]
    for name, lines in functions:
        out.append(f"\t\tFunction : {name}")
        for offset, text in lines:
            out.append(f"        /*{offset:04x}*/ {text:60s} /* 0x0000000000000000 */")
            out.append(" " * 80 + f"/* 0x{HIGH_WORD:016x} */")
    return "\n".join(out) + "\n"


def families_text(least=2, more=""):
    with open(os.path.join(fr.DATA, "families.txt"), encoding="utf-8") as f:
        ring = next(line for line in f if line.startswith("ring |"))
    parts = [p.strip() for p in ring.split(" | ")]
    parts[1] = str(least)
    return " | ".join(parts) + "\n" + more


class Run:
    """A data folder of the tool with a family file and a list, and the tool's calls on it with
    the binary's kernels given."""

    def __init__(self, test, listed, families=None, nvcc="13.4.92"):
        self.folder = tempfile.TemporaryDirectory()
        test.addCleanup(self.folder.cleanup)
        self.data = self.folder.name
        with open(os.path.join(self.data, "families.txt"), "w", encoding="utf-8") as f:
            f.write(families or families_text())
        if listed is not None:
            with open(os.path.join(self.data, "sm_89.txt"), "w", encoding="utf-8") as f:
                f.write(f"# a list\n# nvcc {nvcc}\n" + "".join(line + "\n" for line in listed))

    def call(self, command, found, held=None, nvcc="13.4.92"):
        args = argparse.Namespace(binary="binary", arch="89", nvcc=nvcc, cuda_bin=None,
                                  data=self.data)
        held = held if held is not None else {"ring": len(found)}
        real = fr.binary_counts
        fr.binary_counts = lambda a, families: ("sm_89", dict(found), dict(held))
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                try:
                    code = command(args)
                except SystemExit as stop:
                    code = stop.code
        finally:
            fr.binary_counts = real
        return code, out.getvalue()

    def listed(self):
        with open(os.path.join(self.data, "sm_89.txt"), encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip() and not line.startswith("#")]


A, B, C = ("ring", "a tile"), ("ring", "b tile"), ("ring", "c tile")


class FamiliesTest(unittest.TestCase):
    def test_the_kept_families_name_their_kernels(self):
        families = fr.read_families(fr.DATA)
        self.assertIn("ring", [f.name for f in families])
        family, match = fr.family_of(families, LAUNCH)
        self.assertEqual((family.name, family.key(match)), LAUNCH_KEY)
        self.assertEqual(family.opcodes(match), ["LDGSTS"])
        family, match = fr.family_of(families, OWN)
        self.assertEqual((family.name, family.key(match)), OWN_KEY)
        self.assertEqual(family.opcodes(match), ["LDGSTS", "FMNMX"])
        self.assertIsNone(fr.family_of(families, "_ZN8ninferno3ops6detail4rmma11rmma_kernelEv"))
        # A grid of neighboring passes has the same hot loop and no gate argument.
        adjacent = (LAUNCH.replace("ELi128E", "ELi64E")
                    .replace("8CallArgsILb0EE", "14AdjacentPassesE"))
        family, match = fr.family_of(families, adjacent)
        self.assertEqual((family.name, family.key(match)),
                         ("ring", "Q45K4 64x1 64 columns 16 bits launch AdjacentPasses"))
        self.assertEqual(family.opcodes(match), ["LDGSTS"])
        # A codec without a template argument of its own has no number in its name.
        plain = LAUNCH.replace("4Q45KILi4EE", "3Q6K")
        family, match = fr.family_of(families, plain)
        self.assertEqual(family.key(match), "Q6K 128x1 64 columns 16 bits launch plain")

    def test_a_family_is_a_line_of_the_file(self):
        more = "wide | 1 | 0.5 | wide_kernelILi(?P<columns>\\d+)E | {columns} columns | LDS\n"
        run = Run(self, None, families_text(more=more))
        families = fr.read_families(run.data)
        self.assertEqual([f.name for f in families], ["ring", "wide"])
        family, match = fr.family_of(families, "_ZN8ninferno11wide_kernelILi96EEEvv")
        self.assertEqual((family.name, family.key(match), family.opcodes(match)),
                         ("wide", "96 columns", ["LDS"]))

    def test_a_line_that_says_no_family_is_refused(self):
        for line in ("ring | 2 | 0.5 | ring_kernel | {columns}\n",              # five fields
                     "ring | two | 0.5 | ring_kernel | a tile | LDGSTS\n",      # not a count
                     "ring | 2 | few | ring_kernel | a tile | LDGSTS\n",        # not a mean
                     "ring | 2 | 0.5 | ring_kernel | {columns} | LDGSTS\n",     # no such group
                     "ring | 2 | 0.5 | ring_(kernel | a tile | LDGSTS\n",       # not a pattern
                     "ring | 2 | 0.5 | ring_kernel | a tile | LDGSTS when 1\n",  # not a condition
                     "# nothing\n"):
            run = Run(self, None, line)
            out = io.StringIO()
            with self.assertRaises(SystemExit, msg=line), contextlib.redirect_stderr(out), \
                    contextlib.redirect_stdout(out):
                fr.read_families(run.data)

    def test_the_kept_lists_parse_and_say_their_reasons(self):
        families = {f.name for f in fr.read_families(fr.DATA)}
        lists = sorted(Path(fr.DATA).glob("sm_*.txt"))
        for path in lists:
            nvcc, allowed = fr.read_list(str(path))
            self.assertIsNotNone(nvcc, path.name)
            for (family, kernel), (most, reason) in allowed.items():
                self.assertIn(family, families, f"{path.name}: {kernel}")
                self.assertGreater(most, 0, f"{path.name}: {kernel}")
                self.assertNotIn(fr.UNEXPLAINED, reason, f"{path.name}: {kernel}")


class HotLoopTest(unittest.TestCase):
    def counts(self, functions):
        return fr.counts_of(sass(functions).splitlines(), fr.read_families(fr.DATA))

    def test_an_iteration_is_the_shortest_through_the_mmas_and_the_family_s_opcodes(self):
        found = self.counts([(LAUNCH, UNIT_LOOP), (OWN, UNIT_LOOP),
                             ("_ZN8ninferno5otherEv", UNIT_LOOP)])
        # The read before the first MMA and the write at the end; the close's three reads and the
        # first loop's are not an iteration's. An own tile runs through its quantizer's two more.
        self.assertEqual(found, {LAUNCH_KEY: 2, OWN_KEY: 4})

    def test_a_kernel_without_the_loop_is_said(self):
        self.assertEqual(self.counts([(LAUNCH, NO_LOOP)]), {LAUNCH_KEY: None})

    def test_a_kernel_of_two_images_counts_once_by_its_worst(self):
        clean = [(o, "NOP ;" if o in (0x120, 0x1e0) else t) for o, t in UNIT_LOOP]
        self.assertEqual(self.counts([(LAUNCH, clean)]), {LAUNCH_KEY: 0})
        self.assertEqual(self.counts([(LAUNCH, clean), (LAUNCH, UNIT_LOOP)]), {LAUNCH_KEY: 2})
        self.assertEqual(self.counts([(LAUNCH, UNIT_LOOP), (LAUNCH, clean)]), {LAUNCH_KEY: 2})
        self.assertEqual(self.counts([(LAUNCH, NO_LOOP), (LAUNCH, UNIT_LOOP)]), {LAUNCH_KEY: None})
        self.assertEqual(self.counts([(LAUNCH, UNIT_LOOP), (LAUNCH, NO_LOOP)]), {LAUNCH_KEY: None})


class CheckTest(unittest.TestCase):
    LIST = ["ring | a tile | 2 | its sums fill the registers"]

    def test_the_listed_alone_pass(self):
        code, out = Run(self, self.LIST).call(fr.check, {A: 2, B: 0})
        self.assertEqual(code, 0, out)
        self.assertIn("ring 2 kernels, 1 with the frame in the loop; 1 listed", out)

    def test_more_than_its_line_or_no_line_fails(self):
        for found, said in (({A: 3, B: 0}, "ring | a tile: 3 reads and writes of the frame an "
                                           "iteration, 2 allowed"),
                            ({A: 2, B: 1}, "ring | b tile: 1 reads and writes of the frame an "
                                           "iteration\n"),
                            ({A: 2, B: None}, "ring | b tile: the hot loop is not found")):
            code, out = Run(self, self.LIST).call(fr.check, found)
            self.assertEqual(code, 1, out)
            self.assertIn("FAIL: " + said, out)

    def test_a_line_is_kept_true(self):
        # A line that allows more than its kernel has, names no kernel or says no reason.
        code, out = Run(self, self.LIST).call(fr.check, {A: 1, B: 0})
        self.assertEqual(code, 1, out)
        self.assertIn("ring | a tile: 1 an iteration, its line allows 2: lower the line", out)
        code, out = Run(self, self.LIST + ["ring | c tile | 1 | gone"]).call(fr.check, {A: 2, B: 0})
        self.assertEqual(code, 1, out)
        self.assertIn("ring | c tile: no such kernel in the binary, drop its line", out)
        code, out = Run(self, [f"ring | a tile | 2 | {fr.UNEXPLAINED}"]).call(fr.check, {A: 2, B: 0})
        self.assertEqual(code, 1, out)
        self.assertIn("ring | a tile: its line says no reason", out)

    def test_another_compiler_is_held_to_the_mean_alone(self):
        many = {("ring", f"tile {i}"): 0 for i in range(18)}
        # Five in twenty kernels, whichever have them: 0.25 a kernel. The list is not asked.
        for found in ({**many, A: 5, B: 0}, {**many, A: 1, B: 4}):
            code, out = Run(self, self.LIST).call(fr.check, found, nvcc="13.2.51")
            self.assertEqual(code, 77, out)
            self.assertTrue(out.strip().splitlines()[-1].startswith(
                "FRAME READS NOT CHECKED: build nvcc 13.2.51, list nvcc 13.4.92 (sm_89)"), out)
        code, out = Run(self, self.LIST).call(fr.check, {**many, A: 5, B: 1}, nvcc="13.2.51")
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL: ring: 6 reads and writes of the frame an iteration in 20 kernels, "
                      "0.30 a kernel for the 0.25 allowed any compiler", out)
        code, out = Run(self, self.LIST).call(fr.check, {**many, A: None}, nvcc="13.2.51")
        self.assertEqual(code, 1, out)
        self.assertIn("FAIL: ring | a tile: the hot loop is not found", out)

    def test_a_family_is_held_to_its_least_where_the_binary_has_it(self):
        code, out = Run(self, self.LIST).call(fr.check, {A: 2}, held={"ring": 1})
        self.assertEqual(code, 1, out)
        self.assertIn("ring: 1 kernels, fewer than its least 2", out)
        more = "wide | 1 | 0.5 | wide_kernel | a wide one | LDS\n"
        run = Run(self, self.LIST + ["wide | gone | 3 | was there"], families_text(more=more))
        code, out = run.call(fr.check, {A: 2, B: 0}, held={"ring": 2, "wide": 0})
        self.assertEqual(code, 0, out)
        self.assertIn("wide not in this binary", out)

    def test_a_list_is_needed(self):
        code, out = Run(self, None).call(fr.check, {A: 0, B: 0})
        self.assertEqual(code, 3, out)


class UpdateTest(unittest.TestCase):
    def test_a_kernel_keeps_its_reason_and_a_new_one_asks_for_it(self):
        run = Run(self, ["ring | a tile | 5 | its sums fill the registers",
                         "ring | c tile | 1 | gone"])
        code, out = run.call(fr.update, {A: 2, B: 1, C: 0})
        self.assertEqual(code, 0, out)
        self.assertEqual(run.listed(), ["ring | a tile | 2 | its sums fill the registers",
                                        f"ring | b tile | 1 | {fr.UNEXPLAINED}"])
        self.assertIn("2 listed", out)
        self.assertIn("1 to explain", out)
        code, out = run.call(fr.check, {A: 2, B: 1, C: 0})
        self.assertEqual(code, 1, out)
        self.assertIn("ring | b tile: its line says no reason", out)

    def test_a_first_list_names_its_compiler(self):
        run = Run(self, None)
        code, out = run.call(fr.update, {A: 0, B: 3}, nvcc="13.4.92")
        self.assertEqual(code, 0, out)
        self.assertEqual(fr.read_list(os.path.join(run.data, "sm_89.txt")),
                         ("13.4.92", {B: (3, fr.UNEXPLAINED)}))

    def test_a_loop_not_found_writes_no_list(self):
        run = Run(self, None)
        code, out = run.call(fr.update, {A: None, B: 3})
        self.assertEqual(code, 1, out)
        self.assertFalse(os.path.exists(os.path.join(run.data, "sm_89.txt")))


if __name__ == "__main__":
    unittest.main()
