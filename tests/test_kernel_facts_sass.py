"""tools/kernel_facts/sass_counts.py and the loop columns of kernel_facts.py (#613 PR-3): the
K loop found from the control flow of a small SASS text shaped like rmma_kernel's (a prologue,
the double-buffered loop with its break in the middle, a row-bound guard around the loads, an
alternative version of a step, an epilogue, a subroutine after EXIT), the heaviest path counted
once, the min-term MMAs told apart, k_iter from the weight MMAs; then the snapshot round trip and
the check's verdicts. No GPU, no CUDA toolkit."""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "kernel_facts"))
import kernel_facts  # noqa: E402
import merge_counts  # noqa: E402
import sass_counts as sc  # noqa: E402


# The high word every fixture instruction carries unless a test gives another: stall 2, yield,
# no scoreboard set or waited on.
DEFAULT_HIGH_WORD = 0x000FE40000000F00


def sass(lines, words=None):
    """A `cuobjdump -sass` function body from (offset, text) pairs, in cuobjdump's layout: the
    low word on the instruction's line, the high word (the control code) alone on the next;
    `words` maps an offset to its high word."""
    out = ["\tcode for sm_89", "\t\tFunction : _Z6kernelv"]
    for offset, text in lines:
        high = (words or {}).get(offset, DEFAULT_HIGH_WORD)
        out.append(f"        /*{offset:04x}*/ {text:60s} /* 0x0000000000000000 */")
        out.append(" " * 80 + f"/* 0x{high:016x} */")
    return "\n".join(out) + "\n"


def high_word(stall, yield_flag=1, write=7, read=7, wait=0):
    """A high word with the given control code (bits 41-57) and nothing else."""
    return (stall | yield_flag << 4 | write << 5 | read << 8 | wait << 11) << 41


# Offsets step by 0x10 as in SASS. The loop runs 0x100 .. 0x300 (the back edge at 0x300); the
# break at 0x1f0 leaves it; 0x120 guards the weight loads of rows past the end; 0x220 picks one of
# two versions of the second step (the tail version at 0x230 with one more check, the plain one
# at 0x280); R52 holds the 1.0 pair for the min-term MMAs.
KERNEL = [
    (0x000, "MOV R1, c[0x0][0x28] ;"),
    (0x010, "S2R R0, SR_TID.X ;"),
    (0x020, "ISETP.GE.AND P0, PT, R0, c[0x0][0x380], PT ;"),
    (0x030, "@P0 EXIT ;"),
    (0x040, "IMAD.MOV.U32 R52, RZ, RZ, 0x3f803f80 ;"),
    (0x050, "MOV R53, 0x3f803f80 ;"),
    (0x060, "LDG.E.128 R4, desc[UR8][R2.64] ;"),
    (0x070, "BRA 0x100 ;"),
    # the loop header: fetch the next step, guarded for rows past the end
    (0x100, "ISETP.GE.AND P1, PT, R10, R11, PT ;"),
    (0x110, "IADD3 R10, R10, 0x1, RZ ;"),
    (0x120, "@P1 BRA 0x160 ;"),
    (0x130, "LDG.E.128 R8, desc[UR8][R2.64+0x100] ;"),
    (0x140, "LDG.E.64 R12, desc[UR8][R2.64+0x200] ;"),
    (0x150, "LD.E.128 R16, desc[UR8][R20.64] ;"),
    # step one: decode, a min-term MMA, two weight MMAs
    (0x160, "LOP3.LUT R24, R4, 0xf0f0f0f, RZ, 0xc0, !PT ;"),
    (0x170, "PRMT R25, R24, 0x5410, R5 ;"),
    (0x180, "FFMA R26, R25, R27, R28 ;"),
    (0x190, "HMMA.16816.F32.BF16 R32, R52, R16, RZ ;"),
    (0x1a0, "HMMA.16816.F32.BF16 R36, R24, R16, R36 ;"),
    (0x1b0, "HMMA.16816.F32.BF16 R40, R24, R18, R40 ;"),
    (0x1c0, "STL [R1], R26 ;"),
    (0x1d0, "ISETP.GE.AND P2, PT, R10, R11, PT ;"),
    (0x1e0, "UIADD3 UR4, UR4, 0x1, URZ ;"),
    (0x1f0, "@P2 BRA 0x400 ;"),
    # step two: the tail version checks between its MMAs, the plain one does not
    (0x200, "LDG.E.128 R4, desc[UR8][R2.64+0x300] ;"),
    (0x210, "ISETP.NE.AND P3, PT, R10, R11, PT ;"),
    (0x220, "@P3 BRA 0x280 ;"),
    (0x230, "HMMA.16816.F32.BF16 R36, R8, R16, R36 ;"),
    (0x240, "ISETP.GE.AND P4, PT, R10, R11, PT ;"),
    (0x250, "@P4 BRA 0x2c0 ;"),
    (0x260, "HMMA.16816.F32.BF16 R40, R8, R18, R40 ;"),
    (0x270, "BRA 0x2c0 ;"),
    (0x280, "HMMA.16816.F32.BF16 R36, R8, R16, R36 ;"),
    (0x290, "HMMA.16816.F32.BF16 R40, R8, R18, R40 ;"),
    (0x2a0, "SHFL.BFLY PT, R44, R26, 0x1, 0x1f ;"),
    (0x2b0, "NOP ;"),
    (0x2c0, "HMMA.16816.F32.BF16 R32, R52, R18, R32 ;"),
    (0x2d0, "LDS.U.128 R48, [R1+0x400] ;"),
    (0x2e0, "LDGSTS.E.BYPASS.128 [R1], desc[UR8][R2.64+0x400] ;"),
    (0x2f0, "ISETP.GE.AND P0, PT, R10, R11, PT ;"),
    (0x300, "@!P0 BRA 0x100 ;"),
    # the epilogue, a slow path called from it, and the exit
    (0x400, "FMUL R36, R36, R30 ;"),
    (0x410, "CALL.REL.NOINC 0x500 ;"),
    (0x420, "STG.E [R6.64], R36 ;"),
    (0x430, "EXIT ;"),
    (0x500, "MUFU.RCP R36, R36 ;"),
    (0x510, "RET.REL.NODEC R20 0x0 ;"),
    (0x520, "BRA 0x520 ;"),
]


def body_of(lines, words=None):
    return sc.parse_functions(sass(lines, words).splitlines())["_Z6kernelv"]


# Control codes read off an sm_86 build of the Q4_K register-MMA kernels (cuobjdump -sass of
# nvcc 13.2), decoded by hand from bits 41-57 of the high word: stall 41-44, yield 45, write
# scoreboard 46-48, read scoreboard 49-51 (7: none), wait mask 52-57.
#   0x000fe200000418ff (HMMA.16816.F32.BF16 R52, R52, R20, RZ): bits 40-63 are 0x000fe2, shifted
#     by one 0x7f1 = 0b111_111_1_0001: stall 1, yield 1, write 7, read 7, wait 0.
#   0x004ff600000418ff (an HMMA after a load): 0x004ff6 >> 1 = 0x27fb = 0b100_111_111_1_1011:
#     stall 11, yield 1, write 7, read 7, wait 0b000100 (scoreboard 2).
#   0x000ea2000c1e1d00 (LDG.E.128 R84, [R10.64]): 0x000ea2 >> 1 = 0x751 = 0b111_010_1_0001:
#     stall 1, yield 1, write 2, read 7, wait 0.
#   0x000fec0000010000 (BAR.SYNC.DEFER_BLOCKING 0x0): 0x7f6: stall 6, yield 1, none.
HMMA_WORD = 0x000FE200000418FF
HMMA_WAITS_SB2 = 0x004FF600000418FF
LDG_SETS_SB2 = 0x000EA2000C1E1D00
BAR_WORD = 0x000FEC0000010000

# The loop of KERNEL with a static schedule: the weight load at 0x130 sets scoreboard 2, the MMA
# at 0x1a0 waits on it; a local load at 0x1c0 sets scoreboard 3, the MMA at 0x2c0 waits on it; a
# local load at the bottom (0x2d0) sets scoreboard 4, the first decode of the next iteration
# (0x160) waits on it through the back edge. Outside the loop: a CTA barrier and a store that
# waits; the unreachable self-branch at 0x520 has stall 0, as ptxas writes it.
SCHEDULED = [(o, {0x1c0: "LDL R26, [R1] ;", 0x2d0: "LDL R48, [R1+0x400] ;",
                  0x400: "BAR.SYNC.DEFER_BLOCKING 0x0 ;"}.get(o, t)) for o, t in KERNEL]
SCHEDULED_WORDS = {
    0x130: LDG_SETS_SB2,
    0x190: HMMA_WORD,
    0x1a0: HMMA_WAITS_SB2,
    0x1c0: high_word(2, write=3),
    0x2c0: high_word(2, wait=1 << 3),
    0x2d0: high_word(2, write=4),
    0x160: high_word(2, wait=1 << 4),
    0x400: BAR_WORD,
    0x420: high_word(2, wait=1 << 1),
    0x520: high_word(0),
}


class LoopFinder(unittest.TestCase):
    def test_counts_of_the_heaviest_iteration(self):
        c = sc.loop_counts(body_of(KERNEL), tiles=2)
        self.assertEqual(c.loops, 1)
        # Both steps, the tail version of the second (one more ISETP and BRA than the plain one,
        # the same MMAs), the guarded loads: never the epilogue, the subroutine or the prologue.
        self.assertEqual(c.mma, 6)
        self.assertEqual(c.mma_ones, 2)
        self.assertEqual(c.mma_shape, "HMMA.16816.F32.BF16")
        # 4 weight MMAs of m16n8k16 over 2 tiles: 32 K per iteration.
        self.assertEqual(c.k_iter, 32)
        self.assertEqual((c.ldg, c.ldg_bytes), (3, 32 * (16 + 8 + 16)))
        self.assertEqual((c.ld, c.ld_bytes), (1, 512))
        self.assertEqual((c.lds, c.lds_bytes), (1, 512))
        self.assertEqual((c.ldgsts, c.ldgsts_bytes), (1, 512))
        self.assertEqual((c.local, c.local_bytes), (1, 128))
        self.assertEqual(c.shfl, 0)  # on the plain version only
        self.assertEqual(c.fp, 1)  # the FFMA; FMUL and MUFU are outside
        self.assertEqual(c.uniform, 1)
        # ISETP x5, IADD3, LOP3, PRMT
        self.assertEqual(c.int, 8)
        # BRA x6: the guard, the break, the version pick, the tail check, the tail's jump to
        # the join, the back edge
        self.assertEqual(c.other, 6)
        self.assertEqual(c.total, 6 + 3 + 1 + 1 + 1 + 1 + 1 + 1 + 8 + 6)

    def test_plain_version_when_it_is_heavier(self):
        # Without its check the tail version is 3 instructions (HMMA, HMMA, BRA) against the plain
        # one's 4 (HMMA, HMMA, SHFL, NOP): the plain path is counted, SHFL included.
        lines = [l for l in KERNEL if l[0] not in (0x240, 0x250)]
        c = sc.loop_counts(body_of(lines), tiles=2)
        self.assertEqual(c.shfl, 1)
        self.assertEqual(c.mma, 6)

    def test_dead_code_takes_no_part(self):
        # A block the entry never reaches that branches into the loop body (a callee would):
        # neither a loop of its own nor a member of the K loop.
        dead = [(0x530, "HMMA.16816.F32.BF16 R36, R8, R16, R36 ;"), (0x540, "BRA 0x160 ;")]
        self.assertEqual(sc.loop_counts(body_of(KERNEL + dead), tiles=2),
                         sc.loop_counts(body_of(KERNEL), tiles=2))

    def test_branch_forms(self):
        # BRA.U on a uniform predicate and BRA.DIV fall through; PT is unconditional; !PT is never
        # taken; the uniform indirect branch is unknown flow; a target outside the function too.
        body = body_of(KERNEL)
        self.assertEqual(sc.branch_edges(False, "BRA.U", "!UP0, 0x530"), (True, True))
        self.assertEqual(sc.branch_edges(False, "BRA.DIV", "~URZ, 0x530"), (True, True))
        self.assertEqual(sc.branch_edges(False, "BRA.CONV", "0x230"), (True, True))  # sm_75
        self.assertEqual(sc.branch_edges(False, "BRA.CONV", "UR6, 0x270"), (True, True))  # sm_86
        self.assertEqual(sc.branch_edges(False, "BRA.U", "UPT, 0x530"), (True, False))
        self.assertEqual(sc.branch_edges(False, "BRA", "!PT, 0x530"), (False, True))
        self.assertEqual(sc.branch_edges(True, "BRA", "0x530"), (True, True))
        self.assertEqual(sc.branch_edges(False, "BRA", "0x530"), (True, False))
        succ = sc.successors(body)
        self.assertEqual(succ[7], [8])  # BRA 0x100 at index 7: the loop header, index 8
        self.assertIsNone(sc.successors(body + [(0x530, False, "BRXU", "UR4 -0x530")]))
        self.assertIsNone(sc.successors(body + [(0x530, False, "BRA", "0x9000")]))

    def test_runtime_mask_shuffle_in_the_loop(self):
        # A runtime-mask __shfl_sync in the K loop as ptxas lays it out (nvcc 13.2, sm_86): a
        # converged warp takes BRA.CONV to the inline SHFL; the fall-through is the emulation
        # (MOV, the CALL of the callee after the last EXIT, a BRA past the SHFL). The emulation
        # is live (#1241) but the counted iteration takes the converged side: FFMA, BRA.CONV,
        # SHFL, ISETP, BRA.
        conv = [(0x000, "MOV R1, R2 ;"), (0x010, "FFMA R4, R5, R6, R4 ;"),
                (0x020, "BRA.CONV UR6, 0x060 ;"), (0x030, "MOV R10, 0x50 ;"),
                (0x040, "CALL.REL.NOINC 0x0b0 ;"), (0x050, "BRA 0x070 ;"),
                (0x060, "SHFL.IDX PT, R3, R3, R4, 0x1f ;"),
                (0x070, "ISETP.GE.AND P0, PT, R1, R3, PT ;"), (0x080, "@!P0 BRA 0x010 ;"),
                (0x090, "EXIT ;"), (0x0a0, "BRA 0x0a0 ;"),
                (0x0b0, "SHFL.IDX PT, R3, R3, R4, 0x1f ;"), (0x0c0, "RET.REL.NODEC R20 0x0 ;")]
        body = body_of(conv)
        c = sc.loop_counts(body, tiles=1)
        self.assertEqual(c.loops, 1)
        self.assertEqual((c.total, c.shfl), (5, 1))
        succ = sc.successors(body)
        self.assertEqual(sorted(succ[2]), [3, 6])  # BRA.CONV: the SHFL and the emulation's MOV
        self.assertTrue(sc.tail_reached(body, 9))  # the callee, by the emulation's CALL
        # __syncwarp(mask): nothing on the taken side, the emulation is MOV, CALL: the
        # iteration is FFMA, BRA.CONV, ISETP, BRA, as a converged warp runs it.
        sync = [(o, t) for o, t in conv if o not in (0x050, 0x060)]
        sync = [(o, "BRA.CONV UR6, 0x070 ;" if o == 0x020 else t) for o, t in sync]
        self.assertEqual(sc.loop_counts(body_of(sync), tiles=1).total, 4)
        # A BRA.CONV whose target lies outside the loop: its fall-through is the only way round,
        # so the iteration takes it rather than losing the loop.
        out = [(o, "BRA.CONV UR6, 0x090 ;" if o == 0x020 else t) for o, t in sync]
        self.assertEqual(sc.loop_counts(body_of(out), tiles=1).loops, 1)

    def test_no_loop_and_unknown_flow(self):
        straight = [l for l in KERNEL if l[0] not in (0x2f0, 0x300)]
        c = sc.loop_counts(body_of(straight), tiles=2)
        self.assertEqual((c.loops, c.mma, c.total, c.k_iter), (0, 0, 0, 0))
        indirect = KERNEL + [(0x530, "BRX R2 -0x530 ;")]
        self.assertEqual(sc.loop_counts(body_of(indirect), tiles=2).loops, 0)
        self.assertEqual(sc.loop_counts([], tiles=2).loops, 0)

    def test_switch_after_the_loop(self):
        # A compiled switch in the epilogue (sm_100 / sm_120a: BSSY, then BRXU through a jump
        # table): its targets are the instructions up to the BSSY's reconvergence point, all
        # forward, so the K loop is counted as without it.
        switch = {0x400: "BSSY.RECONVERGENT B0, 0x420 ;", 0x410: "BRXU UR4 -0x420 ;"}
        lines = [(o, switch.get(o, t)) for o, t in KERNEL]
        body = body_of(lines)
        i = next(i for i, x in enumerate(body) if x[2] == "BRXU")
        self.assertEqual([body[k][0] for k in sc.switch_targets(body, i)], [0x420])
        plain, counted = sc.loop_counts(body_of(KERNEL), tiles=2), sc.loop_counts(body, tiles=2)
        self.assertEqual((counted.loops, counted.k_iter, counted.mma, counted.total),
                         (plain.loops, plain.k_iter, plain.mma, plain.total))
        self.assertGreater(counted.outside_total, 0)
        # Without the BSSY the targets run to the function's last unconditional EXIT: the callee
        # after it is entered by its CALL alone (the CALL before the switch here, as the BRXU
        # took its place).
        lines = [(o, "CALL.REL.NOINC 0x500 ;" if o == 0x400 else t) for o, t in lines]
        body = body_of(lines)
        i = next(i for i, x in enumerate(body) if x[2] == "BRXU")
        self.assertEqual(body[sc.switch_targets(body, i)[-1]][0], 0x430)
        # sm_70's out-of-line BRA.DIV stubs after that EXIT branch back into the K loop (#1226:
        # the MoE activation switch became a BRX there): no target of the switch, so the flow is
        # known and the loop counted as without the switch.
        # (Entered by the loop's BRA.DIV, here the guarded branch at 0x170 in place of the PRMT,
        # and back to the instruction after it.)
        stub = [(0x530, "SHFL.IDX PT, R3, R3, R4, 0x1f ;"), (0x540, "BRA 0x180 ;")]
        div = [(o, "@!P5 BRA.DIV 0x530 ;" if o == 0x170 else t) for o, t in lines]
        body = body_of(div + stub)
        i = next(i for i, x in enumerate(body) if x[2] == "BRXU")
        self.assertEqual(body[sc.switch_targets(body, i)[-1]][0], 0x430)
        stubbed = sc.loop_counts(body, tiles=2)
        self.assertEqual((stubbed.loops, stubbed.k_iter, stubbed.mma),
                         (plain.loops, plain.k_iter, plain.mma))
        # A case ptxas placed after that EXIT, entered by the jump table alone (it branches back
        # to the reconvergence point): no explicit edge reaches it, so the flow is unknown rather
        # than the case dropped from the counts (#1231).
        case = [(0x530, "FADD R36, R36, R30 ;"), (0x540, "BRA 0x420 ;")]
        body = body_of(lines + case)
        i = next(i for i, x in enumerate(body) if x[2] == "BRXU")
        self.assertIsNone(sc.switch_targets(body, i))
        self.assertEqual(sc.loop_counts(body, tiles=2).loops, 0)
        # The same case as a local loop (its own back edge, BRA 0x530 at 0x540): an edge from
        # inside the unentered tail enters nothing, so the flow stays unknown.
        loop = [(0x530, "FADD R36, R36, R30 ;"), (0x540, "@P2 BRA 0x530 ;"), (0x550, "BRA 0x420 ;")]
        body = body_of(lines + loop)
        i = next(i for i, x in enumerate(body) if x[2] == "BRXU")
        self.assertIsNone(sc.switch_targets(body, i))
        # A dead block before the switch (after an unconditional BRA, entered by nothing) whose
        # branch lands on that case enters nothing: the walk starts at the entry.
        dead = body_of([(0x000, "MOV R1, R2 ;"), (0x010, "BRA 0x030 ;"), (0x020, "BRA 0x060 ;"),
                        (0x030, "BRXU UR4 -0x40 ;"), (0x040, "FADD R36, R36, R30 ;"),
                        (0x050, "EXIT ;"), (0x060, "FADD R36, R36, R30 ;"), (0x070, "BRA 0x040 ;")])
        self.assertFalse(sc.tail_reached(dead, 5))
        live = [(o, "@P0 BRA 0x020 ;" if o == 0x010 else t) for o, t in
                [(0x000, "MOV R1, R2 ;"), (0x010, ""), (0x020, "BRA 0x060 ;"), (0x030, "BRXU UR4 -0x40 ;"),
                 (0x040, "FADD R36, R36, R30 ;"), (0x050, "EXIT ;"), (0x060, "FADD R36, R36, R30 ;"),
                 (0x070, "BRA 0x040 ;")]]
        self.assertTrue(sc.tail_reached(body_of(live), 5))
        # A runtime-mask shuffle: BRA.CONV, its fall-through MOV and the CALL of the callee after
        # the last EXIT (ptxas, sm_75 / sm_86): the callee is reached.
        conv = body_of([(0x000, "BRA.CONV 0x030 ;"), (0x010, "MOV R2, 0x40 ;"),
                        (0x020, "CALL.REL.NOINC 0x060 ;"), (0x030, "BRXU UR4 -0x40 ;"),
                        (0x040, "FADD R36, R36, R30 ;"), (0x050, "EXIT ;"),
                        (0x060, "SHFL.IDX PT, R3, R3, R4, 0x1f ;"), (0x070, "RET.REL.NODEC R20 0x0 ;")])
        self.assertTrue(sc.tail_reached(conv, 5))
        # A case between the switch and the EXIT, entered by the jump table alone, that calls a
        # callee after the EXIT: the switch enters it, so its CALL reaches the callee.
        case_call = body_of([(0x000, "MOV R1, R2 ;"), (0x010, "BRXU UR4 -0x20 ;"), (0x020, "EXIT ;"),
                             (0x030, "CALL.REL.NOINC 0x060 ;"), (0x040, "BRA 0x050 ;"), (0x050, "EXIT ;"),
                             (0x060, "FADD R36, R36, R30 ;"), (0x070, "RET.REL.NODEC R20 0x0 ;")])
        self.assertTrue(sc.tail_reached(case_call, 5))
        # tail_reached follows successors' edges: a callee's branch with a predicate operand, a
        # guarded RET and an unguarded BRA.DIV fall through, the closing self-branch's NOP padding is exempt;
        # code after an unguarded KILL is entered by nothing.
        callee = [(0x500, "BRA.U !UP0, 0x520 ;"), (0x510, "FADD R36, R36, R30 ;"),
                  (0x520, "@P1 RET.REL.NODEC R20 0x0 ;"), (0x530, "BRA.DIV ~URZ, 0x550 ;"),
                  (0x540, "RET.REL.NODEC R20 0x0 ;"), (0x550, "RET.REL.NODEC R20 0x0 ;"),
                  (0x560, "BRA 0x560 ;"), (0x570, "NOP ;"), (0x580, "NOP ;")]
        tail = [l for l in lines if l[0] < 0x500] + callee
        body = body_of(tail)
        last = max(k for k, x in enumerate(body) if x[2] == "EXIT" and not x[1])
        self.assertTrue(sc.tail_reached(body, last))
        killed = [l for l in lines if l[0] < 0x500] + [
            (0x500, "MUFU.RCP R36, R36 ;"), (0x510, "KILL ;"),
            (0x520, "FADD R36, R36, R30 ;"), (0x530, "BRA 0x420 ;")]
        body = body_of(killed)
        last = max(k for k, x in enumerate(body) if x[2] == "EXIT" and not x[1])
        self.assertFalse(sc.tail_reached(body, last))
        # A switch before the K loop (the loop's back edge among its targets): unknown flow.
        early = [(o, {0x010: "BRXU UR4 -0x20 ;"}.get(o, t)) for o, t in KERNEL]
        body = body_of(early)
        i = next(i for i, x in enumerate(body) if x[2] == "BRXU")
        self.assertIsNone(sc.switch_targets(body, i))
        self.assertEqual(sc.loop_counts(body, tiles=2).loops, 0)

    def test_ffma_loop_without_tensor_mma(self):
        # Volta's build: the loop with the FFMAs stands in; no shape, no k_iter.
        lines = [(o, t.replace("HMMA.16816.F32.BF16", "FFMA").replace(", RZ ;", ", R0 ;"))
                 for o, t in KERNEL]
        c = sc.loop_counts(body_of(lines), tiles=2)
        self.assertEqual((c.loops, c.mma, c.k_iter, c.mma_shape), (1, 0, 0, "-"))
        self.assertEqual(c.fp, 7)

    def test_idp_marked_loop(self):
        # The R8 decode kernels (#613 PR-10): no tensor-core MMA, the dp4a marks the loop. An FFMA
        # loop beside it (the activation's quantizer) is not a candidate under the IDP marker.
        lines = [(o, t.replace("HMMA.16816.F32.BF16", "IDP.4A.S8.S8").replace(", RZ ;", ", R0 ;"))
                 for o, t in KERNEL]
        c = sc.loop_counts(body_of(lines), tiles=1, marker="IDP")
        # Six dp4a a lane: 6 x 4 x 32 = 768 K values per product; over three products, 256.
        self.assertEqual((c.loops, c.mma, c.k_iter, c.mma_shape), (1, 0, 768, "-"))
        self.assertEqual(sc.loop_counts(body_of(lines), tiles=3, marker="IDP").k_iter, 256)
        self.assertEqual(sc.loop_counts(body_of(lines), tiles=5, marker="IDP").k_iter, 0)
        self.assertEqual(c.int, sc.loop_counts(body_of(KERNEL), tiles=1).int + 6)
        ffma = [(o, t.replace("HMMA.16816.F32.BF16", "FFMA").replace(", RZ ;", ", R0 ;"))
                for o, t in KERNEL]
        self.assertEqual(sc.loop_counts(body_of(ffma), tiles=1, marker="IDP").loops, 0)

    def test_emulated_mma_call(self):
        # sm_70 (#787): the int8 MMA is a CALL to mma_s8_dp4a_call<8> (one m16n8k32) or <4> (one
        # m16n8k16), the callee named in the disassembly; the call counts as that IMMA, so the K
        # loop is found and k_iter is in the MMA branch's units. An unnamed call stays a call.
        callee = "`(_ZN61_INTERNAL_x_ninferno3ops16mma_s8_dp4a_callILi{}EEE4int4S3_5uint45uint2)`"
        def emulated(chunks):
            return [(o, "CALL.ABS.NOINC " + callee.format(chunks) + " ;"
                     if t.startswith("HMMA") else t) for o, t in KERNEL]
        hmma = sc.loop_counts(body_of(KERNEL), tiles=2).mma  # the loop's MMAs (six)
        c8 = sc.loop_counts(body_of(emulated(8)), tiles=2)
        self.assertEqual((c8.loops, c8.mma), (1, hmma))
        self.assertEqual(c8.k_iter, hmma * 32 // 2)
        self.assertTrue(c8.mma_shape.startswith("IMMA.16832."))
        c4 = sc.loop_counts(body_of(emulated(4)), tiles=2)
        self.assertEqual((c4.mma, c4.k_iter), (hmma, hmma * 16 // 2))
        plain = [(o, "CALL.ABS.NOINC 0x0 ;" if t.startswith("HMMA") else t) for o, t in KERNEL]
        self.assertEqual(sc.loop_counts(body_of(plain), tiles=2).mma, 0)
        # #762: the 16-bit products are calls too (mma_bf16_fma_call, mma_f16_fma_call: one
        # m16n8k16 each), the BF16 and FP8 codes' K loops on sm_70; each counts as that HMMA.
        for kind, shape in (("bf16", "HMMA.16816.F32.BF16."), ("f16", "HMMA.16816.F32.EMU")):
            fn = f"mma_{kind}_fma_call"
            named = f"`(_ZN61_INTERNAL_x_ninferno3ops{len(fn)}{fn}E6float45uint45uint2)`"
            calls16 = [(o, "CALL.ABS.NOINC " + named + " ;" if t.startswith("HMMA") else t)
                       for o, t in KERNEL]
            c16 = sc.loop_counts(body_of(calls16), tiles=2)
            self.assertEqual((c16.loops, c16.mma, c16.k_iter), (1, hmma, hmma * 16 // 2))
            self.assertTrue(c16.mma_shape.startswith(shape), c16.mma_shape)
        # cuobjdump -sass prints the linked image's call as 0x0; its relocation names the target.
        elf = [".section .rel.text._Z6kernelv\tREL"] + [
            f"0x{o:x}    _ZN61_INTERNAL_x_ninferno3ops16mma_s8_dp4a_callILi8EEE4int4    R_CUDA_ABS47_34"
            for o, t in KERNEL if t.startswith("HMMA")] + ["", ".section .symtab"]
        calls = sc.relocation_calls(elf)
        body = sc.parse_functions(sass(plain).splitlines(), calls=calls)["_Z6kernelv"]
        c = sc.loop_counts(body, tiles=2)
        self.assertEqual((c.mma, c.k_iter), (hmma, hmma * 32 // 2))
        # #1006 review: a second function's section after a non-rel one is read apart (a
        # relocation-shaped line inside the non-rel section is not recorded, #1014), a <4>
        # relocation counts as the m16n8k16, a call relocated to another symbol stays a call, and an
        # emulated MMA of an unknown width is refused.
        def rel(fn, chunks, symbol=None):
            name = symbol or f"_ZN61_INTERNAL_x_ninferno3ops16mma_s8_dp4a_callILi{chunks}EEE4int4"
            return [f".section .rel.text.{fn}\tREL"] + [
                f"0x{o:x}    {name}    R_CUDA_ABS47_34" for o, t in KERNEL if t.startswith("HMMA")]
        two = (rel("_Z6kernelv", 8) +
               ["", ".section .nv.info._Z6kernelv", "\t.attr 0x1", "0x10    foo    R_CUDA_ABS32_32"] +
               rel("_Z7kernel2v", 4) + ["", ".section .symtab"])
        calls = sc.relocation_calls(two)
        self.assertEqual(sorted(calls), ["_Z6kernelv", "_Z7kernel2v"])
        self.assertFalse(any("foo" in c.values() for c in calls.values()))
        both = sass(plain) + "\n" + sass(plain).replace("_Z6kernelv", "_Z7kernel2v")
        bodies = sc.parse_functions(both.splitlines(), calls=calls)
        c4 = sc.loop_counts(bodies["_Z7kernel2v"], tiles=2)
        self.assertEqual((c4.mma, c4.k_iter), (hmma, hmma * 16 // 2))
        self.assertTrue(c4.mma_shape.startswith("IMMA.16816."))
        other = sc.relocation_calls(rel("_Z6kernelv", 8, "_Z9some_helperv") + [""])
        body = sc.parse_functions(sass(plain).splitlines(), calls=other)["_Z6kernelv"]
        self.assertEqual(sc.loop_counts(body, tiles=2).mma, 0)
        with self.assertRaises(ValueError):
            sc.parse_functions(sass(plain).splitlines(),
                               calls=sc.relocation_calls(rel("_Z6kernelv", 2) + [""]))
        # #1014: a function built in two units has a section in each image, and each unit spells
        # the internal-linkage callee with its own prefix. The same callee width merges (the first
        # spelling kept); another width, or an emulated MMA against another symbol, is refused.
        unit_a = "_ZN40_INTERNAL_b2466db5_4_a_cu_56d27ffb_3200016mma_s8_dp4a_callILi8EEE4int4"
        unit_b = "_ZN34_INTERNAL_a0f3c25b_4_b_cu_109353b216mma_s8_dp4a_callILi8EEE4int4"
        twice = sc.relocation_calls(rel("_Z6kernelv", 8, unit_a) + [""] +
                                    rel("_Z6kernelv", 8, unit_b))
        self.assertEqual(twice, sc.relocation_calls(rel("_Z6kernelv", 8, unit_a) + [""]))
        body = sc.parse_functions(sass(plain).splitlines(), calls=twice)["_Z6kernelv"]
        self.assertEqual(sc.loop_counts(body, tiles=2).mma, hmma)
        with self.assertRaises(ValueError):
            sc.relocation_calls(rel("_Z6kernelv", 8) + [""] + rel("_Z6kernelv", 4) + [""])
        with self.assertRaises(ValueError):
            sc.relocation_calls(rel("_Z6kernelv", 8) + [""] +
                                rel("_Z6kernelv", 8, "_Z9some_helperv"))

    def test_cubin_relocations(self):
        # The sm_70 check reads the emulated-MMA call relocations from the cubins `cuobjdump -xelf`
        # writes (kernel_facts.cubin_relocations), not from the hour-long `cuobjdump -elf` text: the
        # same .rel.text.<function> entries, as the lines relocation_calls reads. A tiny ELF64 with
        # a REL section of two calls, a relocation table of another section (left out) and a
        # RELA-shaped one (24-byte entries) gives the same calls as the text of those sections.
        import struct
        mma = "_ZN61_INTERNAL_x_ninferno3ops16mma_s8_dp4a_callILi8EEE4int4"
        names = [b"", b".shstrtab", b".strtab", b".symtab", b".rel.text._Z6kernelv",
                 b".rel.nv.info._Z6kernelv", b".rel.text._Z7kernel2v", b".text._Z6kernelv"]
        shstr = b"\0".join(names) + b"\0"
        sh_name = [sum(len(n) + 1 for n in names[:i]) for i in range(len(names))]
        strtab = b"\0" + mma.encode() + b"\0_Z9some_helperv\0"
        symtab = bytes(24) + struct.pack("<IBBHQQ", 1, 0x12, 0, 0, 0, 0) + \
            struct.pack("<IBBHQQ", 2 + len(mma), 0x12, 0, 0, 0, 0)
        rel = struct.pack("<QQ", 0x40, 1 << 32 | 0x2B) + struct.pack("<QQ", 0x90, 1 << 32 | 0x2B)
        rel_info = struct.pack("<QQ", 0x10, 2 << 32 | 1)
        rela = struct.pack("<QQq", 0x20, 2 << 32 | 0x2B, 0)
        bodies = [b"", shstr, strtab, symtab, rel, rel_info, rela, bytes(16)]
        offsets, at = [], 64
        for body in bodies:
            offsets.append(at)
            at += len(body)
        shoff = at
        # (type, link, entsize) per section: null, STRTAB x2, SYMTAB, REL, REL, RELA, PROGBITS
        kinds = [(0, 0, 0), (3, 0, 0), (3, 0, 0), (2, 2, 24), (9, 3, 16), (9, 3, 16), (4, 3, 24),
                 (1, 0, 0)]
        header = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9) + struct.pack(
            "<HHIQQQIHHHHHH", 2, 190, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(names), 1)
        sections = b"".join(struct.pack("<IIQQQQIIQQ", sh_name[i], t, 0, 0, offsets[i],
                                        len(bodies[i]), link, 0, 1, ent)
                            for i, (t, link, ent) in enumerate(kinds))
        cubin = header + b"".join(bodies) + sections
        self.assertEqual(kernel_facts.cubin_relocations(cubin), [
            (".rel.text._Z6kernelv", [(0x40, mma), (0x90, mma)]),
            (".rel.text._Z7kernel2v", [(0x20, "_Z9some_helperv")])])
        text = [".section .rel.text._Z6kernelv\tREL", f"0x40    {mma}    R_CUDA_ABS47_34",
                f"0x90    {mma}    R_CUDA_ABS47_34", "", ".section .rel.nv.info._Z6kernelv\tREL",
                "0x10    _Z9some_helperv    R_CUDA_32", "",
                ".section .rel.text._Z7kernel2v\tRELA",
                "0x20    _Z9some_helperv    R_CUDA_ABS47_34", ""]
        self.assertEqual(sc.relocation_calls(kernel_facts.relocation_lines(cubin)),
                         sc.relocation_calls(text))
        # An engine's main image has more sections than e_shnum holds (extended numbering): the
        # count is section 0's sh_size and the name table's index its sh_link.
        ext_header = header[:0x3C] + struct.pack("<HH", 0, 0xFFFF)
        ext_sections = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, len(names), 1, 0, 0, 0) + sections[64:]
        extended = ext_header + b"".join(bodies) + ext_sections
        self.assertEqual(kernel_facts.cubin_relocations(extended),
                         kernel_facts.cubin_relocations(cubin))
        with self.assertRaises(ValueError):
            kernel_facts.cubin_relocations(b"MZ" + bytes(62))

    def test_prologue_loop(self):
        # The R8 kernels' quantizer loop (#613 PR-10): a second loop, marked by F2I, counted into
        # the pro_ columns beside the dp4a loop; none where the body has no F2I loop.
        quantizer = [(0x600 + i * 0x10, t) for i, t in enumerate([
            "LDG.E.128 R4, [R2.64] ;",
            "F2I.NTZ R8, R5 ;",
            "IADD3 R10, R10, 0x1, RZ ;",
            "STS.128 [R12], R4 ;",
            "ISETP.GE.AND P0, PT, R10, R11, PT ;",
            "@!P0 BRA 0x600 ;",
            "BRA 0x430 ;",
        ])]
        lines = [(o, t.replace("HMMA.16816.F32.BF16", "IDP.4A.S8.S8").replace(", RZ ;", ", R0 ;"))
                 for o, t in KERNEL]
        lines = [(o, t) if o != 0x430 else (o, "BRA 0x600 ;") for o, t in lines]
        c = sc.loop_counts(body_of(lines + quantizer), tiles=1, marker="IDP",
                           prologue_marker="F2I")
        self.assertEqual(c.loops, 1)
        self.assertEqual((c.pro_loops, c.pro_total, c.pro_ldg_bytes, c.pro_sts_bytes),
                         (1, 6, 512, 512))
        self.assertEqual(sc.loop_counts(body_of(lines), tiles=1, marker="IDP",
                                        prologue_marker="F2I").pro_loops, 0)
        # An F2I in the dp4a loop (NVFP4's weight decode) does not make it the prologue.
        first = next(o for o, t in lines if t.startswith("IDP"))
        mixed = [(o, "F2I.NTZ R8, R5 ;") if o == first else (o, t) for o, t in lines]
        m = sc.loop_counts(body_of(mixed + quantizer), tiles=1, marker="IDP",
                           prologue_marker="F2I")
        self.assertEqual((m.loops, m.pro_loops, m.pro_total), (1, 1, 6))
        self.assertEqual(sc.loop_counts(body_of(mixed), tiles=1, marker="IDP",
                                        prologue_marker="F2I").pro_loops, 0)
        # The columns follow the pipe counts only where asked, and the row reads back.
        piped = c.with_pipes(True, prologue=True)
        self.assertEqual(len(piped.row()),
                         len(sc.COLUMNS) + len(sc.PIPE_FIELDS) + len(sc.PROLOGUE_FIELDS))
        self.assertEqual(sc.LoopCounts.from_row(piped.row()), piped)
        self.assertEqual(len(c.with_pipes(True).row()), len(sc.COLUMNS) + len(sc.PIPE_FIELDS))

    def test_mixed_shapes_and_odd_k(self):
        lines = [(o, t.replace("HMMA.16816.F32.BF16 R40", "HMMA.1688.F32 R40")) for o, t in KERNEL]
        c = sc.loop_counts(body_of(lines), tiles=2)
        self.assertEqual(c.mma_shape, "HMMA.16816.F32.BF16:4+HMMA.1688.F32:2")
        # 2 x 2048 + 2 x 1024 = 6144 over 256 per tile: 24 K.
        self.assertEqual(c.k_iter, 24)
        self.assertEqual(sc.loop_counts(body_of(lines), tiles=5).k_iter, 0)

    def test_two_candidate_loops(self):
        # A second, unrelated MMA loop after the first: two candidates, the heavier one counted.
        second = [(0x600 + i * 0x10, t) for i, t in enumerate([
            "HMMA.16816.F32.BF16 R36, R8, R16, R36 ;",
            "ISETP.GE.AND P0, PT, R10, R11, PT ;",
            "@!P0 BRA 0x600 ;",
            "EXIT ;",
        ])]
        lines = [(o, t) if o != 0x430 else (o, "BRA 0x600 ;") for o, t in KERNEL] + second
        c = sc.loop_counts(body_of(lines), tiles=2)
        self.assertEqual(c.loops, 2)
        self.assertEqual(c.mma, 6)

    def test_ones_definitions(self):
        # A guarded move of the constant establishes nothing and clears the register; a write
        # whose first operand is a predicate (SHFL.IDX PT, R52) still clears it; HFMA2's constant
        # form counts only with the 1.0 halves; a copy carries it; a redefinition later in the loop
        # reaches the loop's top through the back edge.
        def ones(lines):
            body = body_of(lines)
            return sorted(body[i][0] for i in sc.ones_mma_indices(body, sc.successors(body)))

        self.assertEqual(ones(KERNEL), [0x190, 0x2c0])
        guarded = [(o, "@P0 " + t if o == 0x040 else t) for o, t in KERNEL]
        self.assertEqual(ones(guarded), [])
        shfl = KERNEL[:11] + [(0x155, "SHFL.IDX PT, R52, R53, 0x1, 0x1f ;")] + KERNEL[11:]
        self.assertEqual(ones(shfl), [])
        lop = KERNEL[:11] + [(0x155, "LOP3.LUT P0, R52, R53, 0xf, RZ, 0xc0, !PT ;")] + KERNEL[11:]
        self.assertEqual(ones(lop), [])
        hfma = [(o, "HFMA2 R52, -RZ, RZ, 1.5, 1.5 ;" if o == 0x040 else t) for o, t in KERNEL]
        self.assertEqual(ones(hfma), [])
        hfma = [(o, "HFMA2 R52, -RZ, RZ, 1.875, 1.875 ;" if o == 0x040 else t) for o, t in KERNEL]
        self.assertEqual(ones(hfma), [0x190, 0x2c0])
        copied = [(o, "MOV R60, R52 ;" if o == 0x050 else t) for o, t in KERNEL]
        copied = [(o, t.replace("R52, R18", "R60, R18")) for o, t in copied]
        self.assertEqual(ones(copied), [0x190, 0x2c0])
        # A copy with a modifier on its source (-R52, ~R52, |R52|) makes another pair, not ones:
        # the MMA reading R60 drops out, the one still reading R52 stays.
        for source in ("-R52", "~R52", "|R52|"):
            negated = [(o, t.replace("MOV R60, R52", f"IMAD.MOV.U32 R60, RZ, RZ, {source}"))
                       for o, t in copied]
            self.assertEqual(ones(negated), [0x190], source)
        reuse = [(o, t.replace("MOV R60, R52", "IMAD.MOV.U32 R60, RZ, RZ, R52.reuse"))
                 for o, t in copied]
        self.assertEqual(ones(reuse), [0x190, 0x2c0])
        # R52 rewritten after the MMAs inside the body: the first MMA of the next iteration reads
        # it through the back edge, so neither is ones.
        redefined = KERNEL[:38] + [(0x2d5, "IMAD R52, R52, R53, RZ ;")] + KERNEL[38:]
        self.assertEqual(ones(redefined), [])
        self.assertEqual(sc.operand_tokens("R60, R52.reuse, -RZ, 1.5, c[0x0][0x28], [R2.64+0x10]"),
                         ["R60", "R52", "RZ", "1.5", "c[0x0][0x28]", "[R2.64+0x10]"])
        self.assertEqual(sc.written_registers("SHFL.IDX", "PT, R4, R5, 0x1, 0x1f"), {"R4"})
        self.assertEqual(sc.written_registers("ISETP.GE.AND", "P0, PT, R0, R1, PT"), set())
        self.assertEqual(sc.written_registers("LDG.E.128", "R8, desc[UR8][R2.64]"),
                         {"R8", "R9", "R10", "R11"})
        # RED reduces into memory; REDUX writes a uniform register; the FP64 ops write a pair
        # whatever their suffix, F2F / I2F when the result type is F64.
        self.assertEqual(sc.written_registers("RED.E.ADD.F32.FTZ.RN.STRONG.GPU", "[R2.64], R5"),
                         set())
        self.assertEqual(sc.written_registers("REDUX.SUM", "UR4, R5"), {"UR4"})
        self.assertEqual(sc.written_registers("DADD", "R4, R6, R8"), {"R4", "R5"})
        self.assertEqual(sc.written_registers("DFMA", "R4, R6, R8, R10"), {"R4", "R5"})
        self.assertEqual(sc.written_registers("F2F.F64.F32", "R4, R6"), {"R4", "R5"})
        self.assertEqual(sc.written_registers("I2F.F64.S32", "R4, R6"), {"R4", "R5"})
        self.assertEqual(sc.written_registers("F2F.F32.F64", "R4, R6"), {"R4"})
        self.assertEqual(sc.written_registers("STG.E.128", "desc[UR8][R2.64], R8"), set())

    def test_irreducible_flow(self):
        # Two blocks that enter each other's middles (no header dominates the other): no natural
        # loop, so no K loop; nothing crashes.
        lines = [
            (0x000, "ISETP.GE.AND P0, PT, R0, R1, PT ;"),
            (0x010, "@P0 BRA 0x050 ;"),
            (0x020, "HMMA.16816.F32.BF16 R36, R8, R16, R36 ;"),
            (0x030, "ISETP.GE.AND P1, PT, R0, R1, PT ;"),
            (0x040, "@P1 BRA 0x070 ;"),
            (0x050, "HMMA.16816.F32.BF16 R40, R8, R18, R40 ;"),
            (0x060, "@P0 BRA 0x030 ;"),
            (0x070, "EXIT ;"),
        ]
        c = sc.loop_counts(body_of(lines), tiles=1)
        self.assertEqual((c.loops, c.mma), (0, 0))

    def test_classes_and_widths(self):
        self.assertEqual(sc.classify("IMAD.WIDE.U32"), "int")
        self.assertEqual(sc.classify("HADD2.BF16_V2"), "fp")
        self.assertEqual(sc.classify("ULDC.64"), "uniform")
        self.assertEqual(sc.classify("BSSY.RECONVERGENT"), "other")
        self.assertEqual(sc.classify("LDL.LU"), "local")
        self.assertEqual(sc.classify("QMMA.16864.F32.E2M1"), "mma")
        self.assertEqual([sc.access_bytes(o) for o in ("LDG.E.128", "LDS.64", "LDG.E.U8", "LDS")],
                         [16, 8, 1, 4])

    def test_row_round_trip(self):
        c = sc.loop_counts(body_of(KERNEL), tiles=2)
        self.assertEqual(sc.LoopCounts.from_row(c.row()), c)
        self.assertEqual(len(c.row()), len(sc.COLUMNS))
        loop_only = sc.LoopCounts.from_row(c.row()[:len(sc.LOOP_COLUMNS)])
        self.assertFalse(loop_only.scheduled)
        self.assertEqual(loop_only, c.without_schedule())


class StaticSchedule(unittest.TestCase):
    """The control codes (schema 4): the decode of hand-checked words, the sums over the counted
    iteration and the code outside the loop."""

    def test_control_word_decode(self):
        # (stall, yield, write scoreboard, read scoreboard, wait mask, reuse)
        self.assertEqual(sc.Control(HMMA_WORD).fields(), (1, 1, 7, 7, 0, 0))
        self.assertEqual(sc.Control(HMMA_WAITS_SB2).fields(), (11, 1, 7, 7, 0b000100, 0))
        self.assertEqual(sc.Control(LDG_SETS_SB2).fields(), (1, 1, 2, 7, 0, 0))
        self.assertEqual(sc.Control(BAR_WORD).fields(), (6, 1, 7, 7, 0, 0))
        self.assertEqual(sc.Control(DEFAULT_HIGH_WORD).fields(), (2, 1, 7, 7, 0, 0))
        # The reuse flags (58-61) and the instruction bits below 41 are not the control code.
        self.assertEqual(sc.Control(HMMA_WORD | 0xF << 58).fields(), (1, 1, 7, 7, 0, 0xF))
        self.assertEqual(sc.Control(high_word(15, 0, 5, 0, 0x3F)).fields(), (15, 0, 5, 0, 0x3F, 0))

    def test_the_notes_on_an_instruction_s_schedule_are_no_operands(self):
        # As the cuobjdump of CUDA 12.8 prints sm_120's: what an instruction waits for and sets,
        # and how long the next one waits. The 13s print the operands alone.
        text = "\n".join(["\t\tFunction : _Z6kernelv",
                          "  /*0040*/       ISETP.GE.AND P0, PT, R6, 0x1, PT  &req={1}  "
                          "?WAIT13_END_GROUP; /* 0x000000010600780c */",
                          "  /*0050*/  @!P0 BRA 0x40    &req={2,0}   ?trans5;  /* 0x0000000000f08947 */",
                          "  /*0060*/       LDG.E R5, desc[UR4][R2.64+0xc]  &rd=0x0 &wr=0x2 ?trans1;",
                          "  /*0070*/       EXIT        ?trans5;"])
        body = sc.parse_functions(text.splitlines())["_Z6kernelv"]
        self.assertEqual([(i[0], i[1], i[2], i[3]) for i in body],
                         [(0x40, False, "ISETP.GE.AND", "P0, PT, R6, 0x1, PT"),
                          (0x50, True, "BRA", "0x40"),
                          (0x60, False, "LDG.E", "R5, desc[UR4][R2.64+0xc]"),
                          (0x70, False, "EXIT", "")])
        self.assertEqual(sc.successors(body), [[1], [0, 2], [3], []])

    def test_high_word_follows_its_instruction(self):
        body = body_of(SCHEDULED, SCHEDULED_WORDS)
        self.assertEqual(body[17][0], 0x190)
        self.assertEqual(body[17][4], HMMA_WORD)
        self.assertTrue(all(ins[4] is not None for ins in body))
        # A text without the high words (an older dump) parses with None and no schedule.
        text = "\n".join(l for l in sass(KERNEL).splitlines() if "/*0" in l or "Function" in l)
        bare = sc.parse_functions(text.splitlines())["_Z6kernelv"]
        self.assertTrue(all(ins[4] is None for ins in bare))
        c = sc.loop_counts(bare, tiles=2)
        self.assertFalse(c.scheduled)
        self.assertEqual(c.without_schedule(), sc.loop_counts(body_of(KERNEL), tiles=2)
                         .without_schedule())

    def test_schedule_of_the_fixture(self):
        c = sc.loop_counts(body_of(SCHEDULED, SCHEDULED_WORDS), tiles=2)
        self.assertTrue(c.scheduled)
        self.assertEqual((c.loops, c.mma, c.total, c.local), (1, 6, 29, 2))
        # 29 instructions at stall 2, except the LDG and the first weight MMA at 1 and the MMA
        # that waits on the LDG at 11.
        self.assertEqual(c.stall_sum, 29 * 2 - 1 - 1 + 9)
        # Waits: 0x1a0 on the LDG's scoreboard, 0x2c0 on the LDL at 0x1c0, 0x160 on the LDL at
        # 0x2d0 of the previous iteration; the two last are local.
        self.assertEqual((c.sb_waits, c.sb_waits_local), (3, 2))
        # By what they wait for: 0x1a0 on a global load; the LDL waits on neither class.
        self.assertEqual((c.sb_waits_global, c.sb_waits_shared), (1, 0))
        # Outside: the prologue (0x000-0x070) and the epilogue (0x400-0x430); not the loop's
        # plain version of step two (0x280-0x2b0, a member of the loop off the counted path),
        # not the callee or the self-branch after EXIT.
        self.assertEqual(c.outside_total, 8 + 4)
        self.assertEqual(c.outside_stall, 11 * 2 + 6)
        self.assertEqual((c.outside_waits, c.outside_bar), (1, 1))
        self.assertEqual(c.schedule_problems(), [])
        self.assertGreaterEqual(c.stall_sum, c.total)

    def test_global_waits(self):
        # One wait a iteration exposes the LDG's latency: 0x1a0 on its scoreboard (#613 PR-10).
        c = sc.loop_counts(body_of(SCHEDULED, SCHEDULED_WORDS), tiles=2)
        self.assertEqual(c.glb_waits, 1)
        # The same scoreboard set by a shared load exposes no global latency.
        ldg = [o for o, t in SCHEDULED if t.startswith("LDG")]
        lds = [(o, t.replace("LDG.E", "LDS", 1) if o in ldg else t) for o, t in SCHEDULED]
        self.assertEqual(sc.loop_counts(body_of(lds, SCHEDULED_WORDS), tiles=2).glb_waits, 0)

    def test_global_waits_one_per_burst(self):
        # Two loads issued before any wait return together: the second wait exposes nothing more.
        C = sc.Control
        body = [(0, False, "LDG.E", "R1, [R2]", None), (16, False, "LDG.E", "R3, [R4]", None),
                (32, False, "IADD3", "R5, R1", None), (48, False, "IADD3", "R6, R3", None),
                (64, False, "LDG.E", "R7, [R2]", None), (80, False, "IADD3", "R8, R7", None)]
        words = [high_word(1, write=0), high_word(1, write=1), high_word(1, wait=1 << 0),
                 high_word(1, wait=1 << 1), high_word(1, write=2), high_word(1, wait=1 << 2)]
        control = [C(w) for w in words]
        self.assertEqual(sc.global_waits(body, control, range(6), 1), 2)

    def test_weight_wait_gaps(self):
        # One weight load waited on 3 + 1 + 4 stall clocks after its issue: one exposed wait, gap 8
        # (the function counts the loads its predicate takes: here the streamed ones).
        C = sc.Control
        body = [(0, False, "LDG.E.EF.128", "R8, [R2.64]", None),
                (16, False, "LDG.E.128", "R16, [R4.64]", None),
                (32, False, "IADD3", "R5, R6, R7", None),
                (48, False, "HMMA.16816.F32.BF16", "R20, R8, R16, R20", None)]
        words = [high_word(3, write=0), high_word(1, write=1), high_word(4),
                 high_word(1, wait=(1 << 0) | (1 << 1))]
        control = [C(w) for w in words]
        ef = lambda opcode: sc.base_opcode(opcode) in sc.GLOBAL_LOADS and ".EF" in opcode  # noqa
        self.assertEqual(sc.weight_wait_gaps(body, control, range(4), 1, ef), (1, 8))
        # A ring: the load for the next trip is issued after the wait, so in the second walk
        # its wait comes an iteration later: the gap is the stall from the load to the next
        # walk's wait (3 + 4 = 7).
        ring = [body[3], body[0], body[2]]
        rwords = [high_word(1, wait=1 << 0), high_word(3, write=0), high_word(4)]
        self.assertEqual(sc.weight_wait_gaps(ring, [C(w) for w in rwords], range(3), 2, ef),
                         (1, 7))

    def test_local_wait_needs_the_ldl(self):
        # The same scoreboard set by a shared load is no local wait; a wait in between clears it.
        lds = [(o, "LDS R26, [R1] ;" if o == 0x1c0 else t) for o, t in SCHEDULED]
        c = sc.loop_counts(body_of(lds, SCHEDULED_WORDS), tiles=2)
        self.assertEqual((c.sb_waits, c.sb_waits_local), (3, 1))
        self.assertEqual((c.sb_waits_global, c.sb_waits_shared), (1, 1))  # 0x2c0 on the LDS
        words = dict(SCHEDULED_WORDS)
        words[0x200] = high_word(2, wait=1 << 4)  # waits on the bottom LDL's scoreboard first
        c = sc.loop_counts(body_of(SCHEDULED, words), tiles=2)
        self.assertEqual((c.sb_waits, c.sb_waits_local), (4, 2))  # 0x160 still local, 0x200 not

    def test_no_loop_counts_everything_outside(self):
        straight = [l for l in SCHEDULED if l[0] not in (0x2f0, 0x300)]
        c = sc.loop_counts(body_of(straight, SCHEDULED_WORDS), tiles=2)
        self.assertEqual((c.loops, c.total, c.stall_sum, c.sb_waits), (0, 0, 0, 0))
        self.assertTrue(c.scheduled)
        # Every reachable instruction: 0x000-0x070, 0x100-0x2e0 (0x2f0, 0x300 removed: the
        # alternative step two included), 0x400-0x430.
        self.assertEqual(c.outside_total, 8 + 31 + 4)
        self.assertEqual(c.schedule_problems(), [])
        # An MMQ kernel without a K loop fails the family audit, but at the widths ggml compiles
        # empty (80 and 96 columns), while the kernel is empty: no barrier, a few dozen
        # instructions (#827; this body's 43, its barriers taken out).
        barriers, c.outside_bar = c.outside_bar, 0
        rows = {(2, J, 0, 0): (0, 0, 0, 0, c) for J in (64, 80, 96)}
        self.assertEqual(kernel_facts.family_audit("mmq", rows), ["mmq 2 64 0 0: no K loop"])
        c.outside_bar = 4
        self.assertEqual(kernel_facts.family_audit("mmq", {(2, 80, 0, 0): (0, 0, 0, 0, c)}),
                         [f"mmq 2 80 0 0: no K loop, and not empty ({c.outside_total} "
                          "instructions, 4 barriers)"])
        self.assertGreater(barriers, 0)  # the body's own barriers: not an empty kernel either
        c.outside_bar, c.outside_total = 0, kernel_facts.MMQ_EMPTY_INSTRUCTIONS + 1
        self.assertEqual(len(kernel_facts.family_audit("mmq", {(2, 96, 0, 0): (0, 0, 0, 0, c)})), 1)
        # An unknown flow counts nothing, the schedule's parts too: not taken for an empty kernel.
        unknown = sc.loop_counts(body_of([(0x000, "BRX R2 -0x10 ;")], {0x000: high_word(1)}))
        self.assertTrue(unknown.scheduled)
        self.assertEqual((unknown.loops, unknown.outside_total), (0, 0))
        self.assertEqual(len(kernel_facts.family_audit("mmq", {(2, 80, 0, 0): (0, 0, 0, 0, unknown)})), 1)

    def test_i8_audit(self):
        # One loop, one barrier and k_iter 2048 pass; an empty build's kernel (no loop, a few
        # instructions, no barrier) passes; anything else is named.
        from types import SimpleNamespace as N
        ok = N(loops=1, bar=1, k_iter=kernel_facts.I8_K_ITER, scheduled=True, outside_bar=0,
               outside_total=900, schedule_problems=lambda: [])
        key = (4, 2, 4, 4, 0)
        self.assertEqual(kernel_facts.family_audit("i8", {key: (0, 0, 0, 0, ok)}), [])
        empty = N(loops=0, bar=0, k_iter=0, scheduled=True, outside_bar=0, outside_total=2,
                    schedule_problems=lambda: [])
        self.assertEqual(kernel_facts.family_audit("i8", {key: (0, 0, 0, 0, empty)}), [])
        lost = N(loops=0, bar=0, k_iter=0, scheduled=True, outside_bar=1, outside_total=900, schedule_problems=lambda: [])
        self.assertEqual(len(kernel_facts.family_audit("i8", {key: (0, 0, 0, 0, lost)})), 1)
        two = N(loops=2, bar=2, k_iter=1024, scheduled=True, outside_bar=0, outside_total=900, schedule_problems=lambda: [])
        problems = kernel_facts.family_audit("i8", {key: (0, 0, 0, 0, two)})
        self.assertEqual(len(problems), 1)
        for what in ("2 candidate loops", "2 barriers", "k_iter 1024"):
            self.assertIn(what, problems[0])

    def test_vecmma_audit_by_arch(self):
        # The few-row MMA tile (#1162): below sm_80 its MMA is a trap stand-in, so a loop with no
        # MMA passes there; on sm_80 and later the same row is named.
        from types import SimpleNamespace as N
        bare = N(mma=0, loops=1, bar=0, k_iter=0, scheduled=True, outside_bar=0,
                 outside_total=900, schedule_problems=lambda: [])
        rows = {(12, 0): (0, 0, 0, 0, bare)}
        self.assertEqual(kernel_facts.family_audit("vecmma", rows, "75"), [])
        self.assertEqual(kernel_facts.family_audit("vecmma", rows, "70"), [])
        named = kernel_facts.family_audit("vecmma", rows, "86")
        self.assertEqual(len(named), 1)
        self.assertIn("no MMA in the loop", named[0])
        self.assertEqual(len(kernel_facts.family_audit("vecmma", rows, "120a")), 1)

    def test_problems(self):
        c = sc.loop_counts(body_of(SCHEDULED, SCHEDULED_WORDS), tiles=2)
        c.stall_sum = c.total - 1
        self.assertIn("stall_sum", c.schedule_problems()[0])
        c = sc.loop_counts(body_of(SCHEDULED, SCHEDULED_WORDS), tiles=2)
        c.sb_waits_local = c.sb_waits + 1
        self.assertEqual(len(c.schedule_problems()), 1)
        c = sc.loop_counts(body_of(SCHEDULED, SCHEDULED_WORDS), tiles=2)
        c.outside_bar = c.outside_total + 1
        self.assertEqual(len(c.schedule_problems()), 1)
        self.assertEqual(c.without_schedule().schedule_problems(), [])


class MergeCopies(unittest.TestCase):
    """merge_counts.py: an instance compiled into several files' code comes once a copy."""

    NAME = "_ZN8ninferno27causal_natural_merge_kernelINS_14CausalGeometryILi256ELi16ELi4EEELi64ELb0ELb0ELb0ELb0ELb0ELb0EEEvv"

    def copy(self, before):
        load, bar = "LDG.E.128 R4, desc[UR8][R2.64] ;", "BAR.SYNC.DEFER_BLOCKING 0x0 ;"
        body = ["MOV R1, c[0x0][0x28] ;"] * before + [load] * 12 + [bar] + [load] * 4 + [bar, "EXIT ;"]
        return sass([(16 * i, t) for i, t in enumerate(body)]).replace("_Z6kernelv", self.NAME)

    def test_every_copy_is_counted(self):
        self.assertTrue(merge_counts.INSTANCE.search(self.NAME))
        lines = (self.copy(3) + self.copy(3) + self.copy(4)).splitlines()
        self.assertEqual(merge_counts.instance_counts(lines, {self.NAME: 64}),
                         {64: [{"fixed": 17, "stage": 5}, {"fixed": 18, "stage": 5}]})


class Snapshot(unittest.TestCase):
    KEY = ("Bf16Decoder", 1, 4, 1, 1, 1, 0, 0, 0)

    def rows(self, streamed=True):
        c = sc.loop_counts(body_of(KERNEL), tiles=1).with_streamed(streamed)
        return {self.KEY: (48, 0, 0, 1536, c)}

    def test_render_and_parse(self):
        text = kernel_facts.render("89", self.rows(), "13.4.92", "-O3", "abc")
        header, rows = kernel_facts.parse_snapshot(text)
        self.assertEqual(header["arch"], "89")
        self.assertEqual(rows, self.rows())
        self.assertIn("columns " + kernel_facts.COLUMNS, text)
        self.assertIn("schema 6", text)
        self.assertEqual(sum(1 for l in text.splitlines() if not l.startswith("#")), 6 + 1)
        # Rows of a schema 4 file (an --update of another family keeps them) render as schema 4
        # and read back; rows of both schemas in one file are refused (#1196).
        old = kernel_facts.render("89", self.rows(False), "13.4.92", "-O3", "abc")
        self.assertIn("schema 4", old)
        self.assertNotIn("wldg_peak", old)
        self.assertEqual(kernel_facts.parse_snapshot(old)[1], self.rows(False))
        mixed = {**self.rows(False), self.KEY[:-1] + (1,): self.rows()[self.KEY]}
        with self.assertRaises(SystemExit):
            kernel_facts.render("89", mixed, "13.4.92", "-O3", "abc")
        # Schema 5's rows end before the chain (#1310): they too render as they were read.
        five = self.rows()
        five[self.KEY][4].chained = False
        old = kernel_facts.render("89", five, "13.4.92", "-O3", "abc")
        self.assertIn("schema 5", old)
        self.assertNotIn("wldg_chain", old)
        self.assertEqual(kernel_facts.parse_snapshot(old)[1], five)
        with self.assertRaises(SystemExit):
            kernel_facts.render("89", {**five, self.KEY[:-1] + (1,): self.rows()[self.KEY]},
                                "13.4.92", "-O3", "abc")

    def test_weight_loads_in_flight_are_the_streamed_ones(self):
        # The register-MMA rows count the streamed (.EF, ld.global.cs) loads in flight only: the
        # weights; an activation load (cached) beside them is no weight load (#1196).
        lines = [(0x00, "LDG.E.EF.128 R8, [R2.64] ;"), (0x10, "LDG.E.EF.128 R12, [R2.64+0x10] ;"),
                 (0x20, "LDG.E.128 R16, [R4.64] ;"),
                 (0x30, "HMMA.16816.F32.BF16 R20, R8, R16, R20 ;"),
                 (0x40, "HMMA.16816.F32.BF16 R24, R12, R18, R24 ;"),
                 (0x50, "IADD3 R2, R2, 0x400, RZ ;"), (0x60, "@!P0 BRA 0x0 ;")]
        iteration = range(len(lines))
        body = body_of(lines)
        ef = lambda opcode: sc.base_opcode(opcode) in sc.GLOBAL_LOADS and ".EF" in opcode  # noqa
        self.assertEqual(sc.peak_loads_in_flight(body, None, iteration, 2, ef), (2, 32))
        every = lambda opcode: sc.base_opcode(opcode) in sc.GLOBAL_LOADS  # noqa: E731
        self.assertEqual(sc.peak_loads_in_flight(body, None, iteration, 2, every), (3, 48))
        c = sc.loop_counts(body_of(KERNEL), tiles=1).with_streamed()
        c.wldg_peak, c.wldg_peak_bytes, c.wglb_waits, c.wglb_gap = 2, 32, 1, 40
        c.wldg_chain = 210
        self.assertEqual(c.columns()[-5:], sc.STREAM_FIELDS)
        self.assertEqual(sc.LoopCounts.from_row(c.row()), c)
        with self.assertRaises(AssertionError):
            sc.LoopCounts().with_pipes().with_streamed()  # a section row carries no weight loads

    def test_a_lone_warps_chain(self):
        # The latencies waited for one after another (weight_chain, #1310): two loads of one line
        # cost one, a load of the next line that is asked for only once the first is back a second,
        # and an activation, an MMA's operand as it is, none.
        def control(wait_mask, write_barrier=sc.NO_BARRIER):
            code = 1 | write_barrier << 5 | sc.NO_BARRIER << 8 | wait_mask << 11
            return sc.Control(code << 41)

        def chain(lines, controls):
            return sc.weight_chain(body_of(lines), controls, list(range(len(lines))))

        def lines(offset):
            return [(0x00, "LDG.E R8, desc[UR4][R2.64] ;"),
                    (0x10, "LOP3.LUT R9, R8, 0xf, RZ, 0xc0, !PT ;"),
                    (0x20, f"LDG.E R10, desc[UR4][R2.64+{offset}] ;"),
                    (0x30, "LOP3.LUT R11, R10, 0xf, RZ, 0xc0, !PT ;"),
                    (0x40, "LDG.E.64 R12, desc[UR4][R4.64] ;"),
                    (0x50, "HMMA.16816.F32.BF16 R16, R8, R12, R16 ;"),
                    (0x60, "IADD3 R2, R2, 0x400, RZ ;")]
        waits = [control(0, 0), control(1), control(0, 1), control(2), control(0, 2), control(4),
                 control(0)]
        one, two = chain(lines("0x10"), waits), chain(lines("0x80"), waits)
        self.assertTrue(100 <= one < 120, one)
        self.assertTrue(200 <= two < 220, two)
        # Asked for together, the two lines cost one.
        together = [waits[0], control(0), waits[2], control(3)] + waits[4:]
        self.assertTrue(100 <= chain(lines("0x80"), together) < 120)

    def test_replica_l1_latency_per_arch(self):
        # The replica prices a spill at the arch's isa_probe L1 hit latency, as the engine's
        # calibration_of does; an arch with no ISA row (sm_80) takes kL1HitLatencyCycles (32).
        repo = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(repo / "tools" / "bench"))
        import rmma_counted_replica as replica
        self.assertAlmostEqual(replica.l1_latency_of(str(repo), 86), 33.034, places=3)
        self.assertAlmostEqual(replica.l1_latency_of(str(repo), 120), 38.01, places=3)
        self.assertEqual(replica.l1_latency_of(str(repo), 80), 32.0)

    def test_replica_keeps_both_local_columns(self):
        # A snapshot names two fields `local`: the kernel's local memory in bytes and the K
        # loop's local-memory instructions. The replica matches a sweep's kernel by its stack and
        # local bytes and prices the loop's reloads by their count: a spilled kernel (a stack
        # frame, reloads in the loop) is found by its own bytes, not by its instruction count.
        repo = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(repo / "tools" / "bench"))
        import rmma_counted_replica as replica
        snap = replica.load_snapshot(str(repo), "86")
        spilled = [(key, i) for key, insts in snap.items() for i in insts
                   if i["stack"] > 0 and i["local"] > 0 and i["local"] != i["local_mem"]]
        self.assertTrue(spilled)
        fmt_of = {dec: fmt for fmt, decs in replica.DECODERS.items() for dec in decs}
        found = 0
        for (dec, wm, wk, mt, nt, c, epilogue), i in spilled:
            if dec not in fmt_of:
                continue
            inst, how = replica.find_instance(snap, fmt_of[dec], (mt, nt, wm, wk, c), epilogue,
                                              i["registers"], i["stack"] + i["local_mem"])
            self.assertIn(how, ("ok", "ambiguous"))
            self.assertEqual((inst["registers"], inst["stack"] + inst["local_mem"]),
                             (i["registers"], i["stack"] + i["local_mem"]))
            found += 1
        self.assertGreater(found, 0)

    def test_schema_one_parses_without_loops(self):
        text = ("arch 89\nnvcc 13.4.92\nkernels 1\ncolumns " +
                " ".join(kernel_facts.COLUMNS.split()[:14]) +
                "\nrmma Bf16Decoder 1 4 1 1 1 0 0 0 48 0 0 1536\n")
        _, rows = kernel_facts.parse_snapshot(text)
        self.assertEqual(rows[self.KEY], (48, 0, 0, 1536, None))

    def test_loop_audit(self):
        rows = self.rows()
        self.assertEqual(kernel_facts.loop_audit(rows), [])
        other = ("Bf16Decoder", 4, 1, 1, 1, 1, 0, 0, 0)
        c = sc.LoopCounts()
        rows[other] = (48, 0, 0, 0, c)
        lines = kernel_facts.loop_audit(rows)
        self.assertEqual(len(lines), 3)
        self.assertIn("without a K loop", lines[0])
        self.assertIn("k_iter differs", lines[1])
        self.assertIn("1 of 2 kernels have no control codes", lines[2])
        c.scheduled = True
        c.stall_sum = -1
        self.assertIn("stall_sum -1 < total 0", kernel_facts.loop_audit(rows)[2])

    def test_rows_match_the_columns_line(self):
        text = kernel_facts.render("89", self.rows(), "13.4.92", "-O3", "abc")
        lines = text.splitlines()
        row = next(l for l in lines if l.startswith("rmma "))
        short = text.replace(row, " ".join(row.split()[:14]))
        with self.assertRaises(SystemExit):
            kernel_facts.parse_snapshot(short)  # a 14-field row under the loop columns
        columns = next(l for l in lines if l.startswith("columns "))
        schema1 = text.replace(columns, " ".join(columns.split()[:15]))
        with self.assertRaises(SystemExit):
            kernel_facts.parse_snapshot(schema1)  # a 37-field row under the resource columns
        with self.assertRaises(SystemExit):
            kernel_facts.parse_snapshot(text.replace(columns + "\n", ""))  # no columns line
        _, rows = kernel_facts.parse_snapshot(schema1.replace(row, " ".join(row.split()[:14])))
        self.assertEqual(rows[self.KEY][4], None)

    def test_name_batches(self):
        names = [f"_Z{i:04d}" + "x" * 90 for i in range(100)]  # 96 characters each
        batches = kernel_facts.name_batches(names, batch=256, max_chars=1000)
        self.assertEqual(sum(len(b) for b in batches), 100)
        self.assertTrue(all(len(",".join(b)) <= 1000 for b in batches))
        self.assertEqual(len(batches[0]), 10)  # 10 x 96 + 9 commas = 969
        self.assertEqual([len(b) for b in kernel_facts.name_batches(names, batch=30)], [30, 30, 30, 10])
        self.assertEqual(kernel_facts.name_batches(names, batch=0), [names])
        self.assertEqual(kernel_facts.name_batches(["a" * 50], batch=4, max_chars=10), [["a" * 50]])

    def test_sass_batches_run_in_parallel_and_read_in_order(self):
        # The batches run several at a time, a later one may finish first; the lines come back in
        # batch order, at most one batch finished ahead of the reader, a failed batch still fails
        # the pass, and a reader that stops early kills the runs left without an error.
        import threading
        import time
        names = [f"_Zk{i}" for i in range(10)]
        popen, cuda_tool = kernel_facts.subprocess.Popen, kernel_facts.cuda_tool
        started, killed, release = [], [], threading.Event()

        class FakePopen:
            def __init__(self, command, stdout, stderr, **kwargs):
                self.chunk = command[command.index("-fun") + 1]
                self.fails = "_Zk9" in self.chunk and "fail" in command
                self.blocks = "hang" in command and not self.chunk.startswith("_Zk0")
                self.out, self.err, self.code = stdout, stderr, None
                started.append(self.chunk)

            def wait(self):
                if self.blocks:
                    release.wait(5)
                    return self.code if self.code is not None else 0
                time.sleep(0.05 if self.chunk.startswith("_Zk0") else 0)  # the first ends last
                if self.fails:
                    self.err.write("boom")
                    return 1
                self.out.write("".join(f"Function : {n}\n" for n in self.chunk.split(",")))
                return 0

            def kill(self):
                killed.append(self.chunk)
                self.code = -9
                release.set()
        kernel_facts.subprocess.Popen = FakePopen
        kernel_facts.cuda_tool = lambda name, cuda_bin: "cuobjdump"
        try:
            lines = list(kernel_facts.sass_lines("b", None, "89", names=names, batch=3, jobs=2))
            self.assertEqual(lines, [f"Function : {n}\n" for n in names])
            with self.assertRaises(SystemExit):
                list(kernel_facts.sass_lines("fail", None, "89", names=names, batch=3, jobs=2))
            started.clear()
            reader = kernel_facts.sass_lines("hang", None, "89", names=names, batch=3, jobs=2)
            self.assertEqual(next(reader), "Function : _Zk0\n")
            self.assertLessEqual(len(started), 4)  # jobs + 1 ahead, then one as the first is read
            reader.close()  # no SystemExit: the killed runs are not failures
            self.assertTrue(killed)
        finally:
            kernel_facts.subprocess.Popen, kernel_facts.cuda_tool = popen, cuda_tool

    def test_sass_jobs(self):
        environ = dict(os.environ)
        try:
            os.environ["NINFERNO_SASS_JOBS"] = "3"
            self.assertEqual(kernel_facts.sass_jobs(), 3)
            os.environ["NINFERNO_SASS_JOBS"] = "x"
            with self.assertRaises(SystemExit):
                kernel_facts.sass_jobs()
            del os.environ["NINFERNO_SASS_JOBS"]
            self.assertTrue(1 <= kernel_facts.sass_jobs() <= 8)
        finally:
            os.environ.clear()
            os.environ.update(environ)

    def test_key_tiles(self):
        self.assertEqual(kernel_facts.key_tiles(("D", 4, 1, 2, 4, 1, 0, 0, 0)), 8)
        self.assertEqual(kernel_facts.key_tiles(("D", 4, 1, 2, 4, 1, 2, 0, 0)), 16)


class Check(unittest.TestCase):
    """`check` against a saved resource dump and SASS: equal, a changed count, another nvcc, the
    resources alone, a schema 1 snapshot."""

    SYMBOL = "_ZN3ops11rmma_kernelIvEEvv"
    DUMP = "\n".join(("Fatbin elf code:", "================", "arch = sm_89", "",
                      "Resource usage:", " Common:", "  GLOBAL:0", " Function " + SYMBOL + ":",
                      "  REG:48 STACK:0 SHARED:1536 LOCAL:0", ""))

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        (self.root / "usage.txt").write_text(self.DUMP)
        (self.root / "sass.txt").write_text(sass(KERNEL).replace("_Z6kernelv", self.SYMBOL))
        # The demangler is the toolkit's: stand in for it, and for the symbol's key.
        self.saved = (kernel_facts.demangle, kernel_facts.rmma_key)
        kernel_facts.demangle = lambda names, cuda_bin: {n: n for n in names}
        kernel_facts.rmma_key = lambda name: Snapshot.KEY if name == self.SYMBOL else None

    def tearDown(self):
        kernel_facts.demangle, kernel_facts.rmma_key = self.saved
        self.dir.cleanup()

    def run_check(self, expected_text, nvcc="13.4.92", extra=()):
        expected = self.root / "expected.txt"
        expected.write_text(expected_text)
        argv = ["check", "--dump", str(self.root / "usage.txt"), "--sass-dump",
                str(self.root / "sass.txt"), "--expected", str(expected), "--nvcc", nvcc, *extra]
        return kernel_facts.main(argv)

    def expected_text(self, edit=None):
        rows = kernel_facts.extract_rows(None, None, "89", str(self.root / "usage.txt"),
                                         str(self.root / "sass.txt"))
        if edit:
            edit(rows)
        return kernel_facts.render("89", rows, "13.4.92", "-O3", "abc")

    def test_extract(self):
        rows = kernel_facts.extract_rows(None, None, "89", str(self.root / "usage.txt"),
                                         str(self.root / "sass.txt"))
        self.assertEqual(list(rows), [Snapshot.KEY])
        self.assertEqual(rows[Snapshot.KEY][:4], (48, 0, 0, 1536))
        self.assertEqual(rows[Snapshot.KEY][4].k_iter, 64)  # tiles 1: 4 weight MMAs x 16 K

    def test_verdicts(self):
        self.assertEqual(self.run_check(self.expected_text()), 0)

        def bump(rows):
            rows[Snapshot.KEY][4].mma += 1

        self.assertEqual(self.run_check(self.expected_text(bump)), 1)
        # Another nvcc compares the kernel set alone: 77, never a pass, and the last line says
        # so in the form a gate greps (#1509).
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.run_check(self.expected_text(bump), nvcc="13.0.1"), 77)
        self.assertEqual(out.getvalue().splitlines()[-1],
                         "KERNEL FACTS NOT CHECKED: build nvcc 13.0.1, snapshot nvcc 13.4.92 "
                         "(sm_89): resources not compared")
        self.assertEqual(self.run_check(self.expected_text(bump), extra=["--no-sass"]), 0)
        text = self.expected_text()
        resources_only = [" ".join(l.split()[:14]) if l.startswith("rmma ") else
                          " ".join(l.split()[:15]) if l.startswith("columns ") else l
                          for l in text.splitlines()]
        self.assertEqual(self.run_check("\n".join(resources_only) + "\n"), 0)

    def test_stamp(self):
        stamp = self.root / "stamps" / "sm_89"
        text = self.expected_text()
        self.assertEqual(self.run_check(text, extra=["--stamp", str(stamp)]), 0)
        self.assertTrue(stamp.is_file())
        # The same inputs pass again without extracting anything.
        saved = kernel_facts.extract_rows

        def no_extract(*args, **kwargs):
            raise AssertionError("extracted although the stamp holds")

        kernel_facts.extract_rows = no_extract
        try:
            self.assertEqual(self.run_check(text, extra=["--stamp", str(stamp)]), 0)
        finally:
            kernel_facts.extract_rows = saved

        def bump(rows):
            rows[Snapshot.KEY][4].mma += 1

        # Another snapshot (or nvcc) is another check: it runs, fails, and the stamp stays the
        # old pass's, so the next run checks again.
        before = stamp.read_text()
        self.assertEqual(self.run_check(self.expected_text(bump), extra=["--stamp", str(stamp)]), 1)
        self.assertEqual(stamp.read_text(), before)
        # Its NOT CHECKED line stays in this test: ctest_skips.sh reads every line of the log.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.run_check(text, nvcc="13.0.1", extra=["--stamp", str(stamp)]),
                             77)
        self.assertEqual(stamp.read_text(), before)

    def test_stamp_without_inputs(self):
        # A missing snapshot is said as without a stamp, not a traceback.
        argv = ["check", "--dump", str(self.root / "usage.txt"), "--no-sass", "--expected",
                str(self.root / "none.txt"), "--stamp", str(self.root / "stamp")]
        self.assertEqual(kernel_facts.main(argv), 1)
        self.assertFalse((self.root / "stamp").exists())

    def older_schema(self, text, extra=()):
        """`text` (schema 4) rewritten as schema 2, or as schema 3 with `extra` loop columns."""
        n = len(kernel_facts.ROW_HEAD) + len(sc.LOOP_COLUMNS)
        out = []
        for l in text.splitlines():
            if l.startswith("rmma "):
                l = " ".join(l.split()[:n] + ["0"] * len(extra))
            elif l.startswith("columns "):
                l = " ".join(l.split()[:n + 1] + list(extra))
            out.append(l)
        return "\n".join(out) + "\n"

    def test_older_schemas_are_rejected(self):
        # Schema 2 (the loop without the schedule) and schema 3 (plus the critical path) are no
        # longer read: `check` fails on them instead of comparing without the schedule.
        text = self.expected_text()
        chain = ("cp_mma", "cp_ld", "cp_lds", "cp_shfl", "cp_imad", "cp_iadd", "cp_lop3",
                 "cp_prmt", "cp_shf", "cp_hfma2", "cp_ffma", "cp_cvt", "cp_f2f", "cp_other")
        for old in (self.older_schema(text), self.older_schema(text, chain)):
            with self.assertRaises(SystemExit):
                kernel_facts.parse_snapshot(old)
            with self.assertRaises(SystemExit):
                self.run_check(old)
        self.assertEqual(self.run_check(text), 0)

    def test_render_refuses_rows_without_a_schedule(self):
        rows = {k: (*v[:4], v[4].without_schedule()) for k, v in self.rows_of().items()}
        with self.assertRaises(SystemExit):
            kernel_facts.render("89", rows, "13.4.92", "-O3", "abc")

    def rows_of(self):
        return kernel_facts.extract_rows(None, None, "89", str(self.root / "usage.txt"),
                                         str(self.root / "sass.txt"))

    def test_schedule_is_compared(self):
        def later(rows):
            rows[Snapshot.KEY][4].stall_sum += 1

        self.assertEqual(self.run_check(self.expected_text(later)), 1)

    def test_impossible_schedule_fails(self):
        # The revert check: a snapshot whose stall sum is below its instruction count (or whose
        # waits exceed their instructions) is no kernel's and fails `check` before any compare.
        def short(rows):
            c = rows[Snapshot.KEY][4]
            c.stall_sum = c.total - 1

        with self.assertRaises(SystemExit) as raised:
            self.run_check(self.expected_text(short))
        self.assertEqual(raised.exception.code, 3)

        def waits(rows):
            c = rows[Snapshot.KEY][4]
            c.outside_waits = c.outside_total + 1

        with self.assertRaises(SystemExit):
            self.run_check(self.expected_text(waits))


class CommittedSnapshots(unittest.TestCase):
    """Every committed snapshot parses under the reader `check` uses, and every kernel's static
    schedule is one a kernel can have: the stall sums at least the instruction counts, the
    waits within their parts. Nothing ties a snapshot to another table."""

    def test_bounds(self):
        root = Path(__file__).resolve().parents[1] / "src" / "ops" / "generic" / "data" / \
            "kernel_facts"
        # the Windows engines' snapshots too (windows/, embedded by a Windows build)
        files = sorted(root.glob("sm_*.txt")) + sorted(root.glob("windows/sm_*.txt"))
        self.assertTrue(files)
        scheduled = 0
        for path in files:
            header, rows = kernel_facts.parse_snapshot(path.read_text())
            self.assertEqual(header["arch"], path.stem[3:])
            for key, value in rows.items():
                c = value[4]
                if c is None or not c.scheduled:
                    continue
                scheduled += 1
                self.assertGreaterEqual(c.stall_sum, c.total, f"{path.name} {key}")
                self.assertGreaterEqual(c.outside_stall, c.outside_total, f"{path.name} {key}")
                self.assertLessEqual(c.sb_waits_local, c.sb_waits, f"{path.name} {key}")
                self.assertEqual(c.schedule_problems(), [], f"{path.name} {key}")
        print(f"committed snapshots: {len(files)} files, {scheduled} kernels with a schedule")

    def test_windows_snapshots_hold_the_linux_kernels(self):
        # A Windows snapshot (windows/sm_<arch>.txt) describes the same kernels as the Linux one
        # beside it, only their registers and schedules as MSVC-hosted nvcc made them: the same
        # sections, the same keys in each. A kernel added or dropped with the Linux snapshot
        # regenerated and the Windows one not fails here, not hours into a Windows package.
        root = Path(__file__).resolve().parents[1] / "src" / "ops" / "generic" / "data" / \
            "kernel_facts"
        windows = sorted(root.glob("windows/sm_*.txt"))
        for path in windows:
            linux = root / path.name
            self.assertTrue(linux.exists(), f"windows/{path.name} has no Linux snapshot")
            _, w = kernel_facts.parse_sections(path.read_text())
            _, l = kernel_facts.parse_sections(linux.read_text())
            self.assertEqual(sorted(w), sorted(l), f"windows/{path.name}: sections")
            for family in l:
                self.assertEqual(sorted(w[family]["rows"]), sorted(l[family]["rows"]),
                                 f"windows/{path.name}: {family} kernels")
                self.assertEqual(w[family]["nvcc"], l[family]["nvcc"],
                                 f"windows/{path.name}: {family} nvcc")


def elf64(sections):
    """A minimal little-endian ELF64 file: the header, the sections' bytes, then the section
    header table (a null section, `sections` as (name, bytes), and .shstrtab)."""
    import struct
    names = b"\0" + b"".join(n.encode() + b"\0" for n, _ in sections) + b".shstrtab\0"
    body, offsets, at = b"", [], 64
    for _, data in sections:
        offsets.append(at + len(body))
        body += data
    names_at = at + len(body)
    body += names
    shoff = at + len(body)
    headers = [bytes(64)]
    name_at = 1
    for (n, data), offset in zip(sections, offsets):
        headers.append(struct.pack("<IIQQQQIIQQ", name_at, 1, 0, 0, offset, len(data), 0, 0, 1, 0))
        name_at += len(n) + 1
    headers.append(struct.pack("<IIQQQQIIQQ", name_at, 3, 0, 0, names_at, len(names), 0, 0, 1, 0))
    head = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    head += struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(headers),
                        len(headers) - 1)
    return head + body + b"".join(headers)


class StampKey(unittest.TestCase):
    """The stamp's key reads a binary's device code (.nv_fatbin): stripping it or setting its run
    path leaves the key; other device code changes it."""

    def key(self, root, data):
        binary = root / "engine"
        binary.write_bytes(data)
        expected = root / "expected.txt"
        expected.write_text("snapshot\n")

        class Args:
            pass

        a = Args()
        a.binary, a.dump, a.sass_dump, a.expected = str(binary), None, None, str(expected)
        a.nvcc, a.no_sass, a.cuda_bin, a.sass_batch = "13.4.92", False, None, 64
        return kernel_facts.check_key(a)

    def test_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fat = b"fatbin image"
            built = elf64([(".text", b"code" * 8), (".symtab", b"symbols"), (".nv_fatbin", fat)])
            (root / "e").write_bytes(built)
            self.assertEqual(kernel_facts.elf_section(root / "e", ".nv_fatbin"), fat)
            self.assertIsNone(kernel_facts.elf_section(root / "e", ".nv_missing"))
            # Stripped (no .symtab) and with another run path (other .dynamic bytes): same key.
            stripped = elf64([(".text", b"code" * 8), (".dynamic", b"rpath=$ORIGIN/../lib"),
                              (".nv_fatbin", fat)])
            self.assertEqual(self.key(root, built), self.key(root, stripped))
            other = elf64([(".text", b"code" * 8), (".nv_fatbin", b"fatbin imagf")])
            self.assertNotEqual(self.key(root, built), self.key(root, other))
            # A relocatable image the objects left counts too; the images' addresses do not.
            rel = elf64([(".nv_fatbin", fat), ("__nv_relfatbin", b"object image")])
            rel2 = elf64([(".nv_fatbin", fat), ("__nv_relfatbin", b"object imagf")])
            self.assertNotEqual(self.key(root, rel), self.key(root, rel2))
            moved = elf64([(".nv_fatbin", fat), (".nvFatBinSegment", b"addresses 1")])
            moved2 = elf64([(".nv_fatbin", fat), (".nvFatBinSegment", b"addresses 2")])
            self.assertEqual(self.key(root, moved), self.key(root, moved2))
            # Not ELF: the whole file.
            (root / "t").write_bytes(b"not an elf")
            self.assertIsNone(kernel_facts.elf_section(root / "t", ".nv_fatbin"))
            self.assertNotEqual(self.key(root, b"text a"), self.key(root, b"text b"))


class Sections(unittest.TestCase):
    """The section families after the register-MMA rows (#785): ggml's matrix kernel and the
    W4A8 tiles keyed from their demangled symbols, their pipe counts, the section's round trip,
    `extract --update` keeping the rest of the file byte for byte, and `check` comparing a
    section in full under its own nvcc and by its kernel set under another."""

    RMMA = Check.SYMBOL
    MMQ = "_ZL9mul_mat_qIL9ggml_type12ELi32ELb0EL9ggml_prec30EEvPKc"
    MMQ_NAME = "void mul_mat_q<(ggml_type)12, 32, false, (ggml_prec)30>(const char *, int)"
    MMQ_KEY = (12, 32, 0, 30)

    def test_keys(self):
        self.assertEqual(kernel_facts.mmq_key(self.MMQ_NAME), self.MMQ_KEY)
        self.assertIsNone(kernel_facts.mmq_key(
            "void mul_mat_q_stream_k_fixup<(ggml_type)12, 32, false, (ggml_prec)30>(int *)"))
        ns = kernel_facts.NAMESPACE
        classic = (f"void {ns}w4a8_kernel<{ns}W4a8Q45K<(int)4>, {ns}W4a8Schedule<(int)32, "
                   f"(int)128, (int)2, (int)4>, ({ns}Epilogue)2, (int)1>({ns}GemmArgs, "
                   f"{ns}W4a8Activation)")
        self.assertEqual(kernel_facts.w4a8_key(classic), ("W4a8Q45K<4>", 32, 128, 2, 4, 2, 1, 0, 0))
        ws = (f"void {ns}w4a8_ws_kernel<{ns}W4a8Q6K, {ns}W4a8Schedule<128, 64, 4, 2>, "
              f"({ns}Epilogue)0, 3, 4>({ns}GemmArgs, {ns}W4a8Activation)")
        self.assertEqual(kernel_facts.w4a8_key(ws), ("W4a8Q6K", 128, 64, 4, 2, 0, 0, 3, 4))
        self.assertIsNone(kernel_facts.w4a8_key(f"void {ns}w4a8_quantize_kernel(float *)"))
        r8 = (f"void {ns}r8_kernel<{ns}W4a8Q45K<(int)4>, {ns}R8Schedule<(int)4, (int)1>, (int)1, "
              f"({ns}Epilogue)0, (bool)0>({ns}GemmArgs, {ns}W4a8Activation)")
        self.assertEqual(kernel_facts.r8_key(r8), ("W4a8Q45K<4>", 4, 1, 1, 0, 0))
        pre = r8.replace("(int)1, ", "(int)8, ", 1).replace("(bool)0", "true")
        self.assertEqual(kernel_facts.r8_key(pre)[3:], (8, 0, 1))
        self.assertIsNone(kernel_facts.r8_key(classic))
        self.assertIsNone(kernel_facts.w4a8_key(r8))
        self.assertIsNone(kernel_facts.rmma_key(self.MMQ_NAME))
        # The I8 tile sits in generic_i8.cu's anonymous namespace; the quantizer is not keyed.
        i8 = (f"void {ns}(anonymous namespace)::i8_kernel<(int)4, (int)2, (int)3, (int)4, "
              f"({ns}Epilogue)0>({ns}GemmArgs, const signed char *, const float *, const int *, int)")
        self.assertEqual(kernel_facts.i8_key(i8), (4, 2, 3, 4, 0))
        self.assertEqual(kernel_facts.i8_key(i8.replace("(anonymous namespace)", "<unnamed>")),
                         (4, 2, 3, 4, 0))
        self.assertIsNone(kernel_facts.i8_key(
            f"void {ns}(anonymous namespace)::i8_quantize_kernel(const float *, int)"))
        self.assertIsNone(kernel_facts.i8_key(r8))
        # The routed-expert kernels have no section: no family takes them.
        moe = "ninferno::ops::detail::moe::"
        moe_r8 = (f"void {moe}moe_r8_kernel<{ns}W4a8Ggml32<({ns}Ggml32)0>, {ns}R8Schedule<(int)4, "
                  f"(int)1>, (int)1, ({moe}Stage)1>({moe}GemmArgs)")
        self.assertIsNone(kernel_facts.r8_key(moe_r8))

    def test_pipe_counts(self):
        c = sc.loop_counts(body_of(SCHEDULED, SCHEDULED_WORDS), tiles=1)
        # The counted iteration's FFMA (0x180); the FMUL and the barrier are outside the loop.
        self.assertEqual((c.ffma, c.fmul, c.fadd, c.i2f, c.i2fp, c.imad, c.bar),
                         (1, 0, 0, 0, 0, 0, 0))
        self.assertEqual(len(c.row()), len(sc.COLUMNS))  # no pipe columns unless asked
        piped = c.with_pipes()
        self.assertEqual(len(piped.row()), len(sc.COLUMNS) + len(sc.PIPE_FIELDS))
        self.assertEqual(sc.LoopCounts.from_row(piped.row()), piped)
        # The mmq and w4a8 sections' rows: the wait classes after the pipe counts.
        waited = c.with_pipes(waits=True)
        self.assertEqual(len(waited.row()), len(sc.COLUMNS) + len(sc.SECTION_FIELDS))
        self.assertEqual(sc.LoopCounts.from_row(waited.row()), waited)
        # The w4a8 section's rows: the producer warps' loop after the wait classes (#613 PR-6).
        produced = c.with_pipes(waits=True, producer=True)
        self.assertEqual(len(produced.row()), len(sc.COLUMNS) + len(sc.SECTION_FIELDS) +
                         len(sc.PRODUCER_FIELDS))
        self.assertEqual(sc.LoopCounts.from_row(produced.row()), produced)
        with self.assertRaises(AssertionError):
            sc.LoopCounts().with_pipes(producer=True)  # the producer loop rides on the waits
        # The vec section's rows: the K loop's loads in flight after the wait classes (#1185).
        inflight = c.with_pipes(waits=True, inflight=True)
        inflight.ldg_peak, inflight.ldg_peak_bytes = 3, 40
        self.assertEqual(inflight.columns()[-len(sc.INFLIGHT_FIELDS):], sc.INFLIGHT_FIELDS)
        self.assertEqual(len(inflight.row()), len(sc.COLUMNS) + len(sc.SECTION_FIELDS) +
                         len(sc.INFLIGHT_FIELDS))
        self.assertEqual(sc.LoopCounts.from_row(inflight.row()), inflight)
        self.assertEqual(sc.LoopCounts.from_row(inflight.row()).ldg_peak_bytes, 40)
        lines = [(o, {0x170: "I2F.F32.S32 R25, R24 ;", 0x1d0: "IMAD R9, R9, R10, RZ ;",
                      0x210: "BAR.SYNC.DEFER_BLOCKING 0x0 ;"}.get(o, t)) for o, t in KERNEL]
        c = sc.loop_counts(body_of(lines), tiles=1)
        self.assertEqual((c.i2f, c.imad, c.bar), (1, 1, 1))

    def test_loads_in_flight_across_trips_and_widths(self):
        # A software-pipelined loop (#1185): the 16-byte load of R4 issued at the end of one trip
        # is read in the next, after that trip's 8- and 4-byte loads were issued. Walked once
        # (warp_inflight's straight code), a trip's loads count alone: 2 loads, 16 bytes at most.
        # Walked twice, the carried load meets the next trip's two: 3 loads, 16 + 8 + 4 bytes.
        lines = [(0x00, "LDG.E.64 R8, [R2.64] ;"),           # 8 bytes
                 (0x10, "LDG.E R10, [R2.64+0x100] ;"),       # 4 bytes
                 (0x20, "FFMA R20, R4, R5, R20 ;"),          # reads the carried load
                 (0x30, "FFMA R21, R8, R10, R21 ;"),         # both of this trip's: back
                 (0x40, "LDG.E.128 R4, [R2.64+0x200] ;"),    # 16 bytes, read next trip
                 (0x50, "IADD3 R2, R2, 0x400, RZ ;")]
        body = body_of(lines)
        ldg = lambda opcode: sc.base_opcode(opcode) == "LDG"  # noqa: E731
        order = range(len(body))
        self.assertEqual(sc.peak_loads_in_flight(body, None, order, 1, ldg), (2, 16))
        self.assertEqual(sc.peak_loads_in_flight(body, None, order, 2, ldg), (3, 28))
        # The read moved before the next trip's loads: nothing is carried past them.
        early = [lines[2], lines[0], lines[1], lines[3], lines[4], lines[5]]
        self.assertEqual(sc.peak_loads_in_flight(body_of(early), None, order, 2, ldg), (2, 16))
        # Only the accepted loads count: an LDS of the same registers is no global load.
        shared = [lines[0], lines[1], lines[2], lines[3], (0x40, "LDS.128 R4, [R12] ;"), lines[5]]
        self.assertEqual(sc.peak_loads_in_flight(body_of(shared), None, order, 2, ldg), (2, 12))

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        dump = Check.DUMP + "\n".join((" Function " + self.MMQ + ":",
                                       "  REG:195 STACK:0 SHARED:0 LOCAL:0", ""))
        (self.root / "usage.txt").write_text(dump)
        text = sass(KERNEL).replace("_Z6kernelv", self.RMMA) + \
            sass(KERNEL).split("\n", 1)[1].replace("_Z6kernelv", self.MMQ)
        (self.root / "sass.txt").write_text(text)
        self.saved = (kernel_facts.demangle, kernel_facts.rmma_key)
        names = {self.RMMA: self.RMMA, self.MMQ: self.MMQ_NAME}
        kernel_facts.demangle = lambda wanted, cuda_bin: {n: names[n] for n in wanted}
        kernel_facts.rmma_key = lambda name: Snapshot.KEY if name == self.RMMA else None

    def tearDown(self):
        kernel_facts.demangle, kernel_facts.rmma_key = self.saved
        self.dir.cleanup()

    def extract(self, *extra):
        out = self.root / "out.txt"
        argv = ["extract", "--dump", str(self.root / "usage.txt"), "--sass-dump",
                str(self.root / "sass.txt"), "--arch", "89", "--nvcc", "13.4.92", *extra]
        if "--update" not in extra:
            argv += ["-o", str(out)]
        kernel_facts.main(argv)
        return out

    def check(self, expected, nvcc="13.4.92"):
        return kernel_facts.main(["check", "--dump", str(self.root / "usage.txt"), "--sass-dump",
                                  str(self.root / "sass.txt"), "--expected", str(expected),
                                  "--nvcc", nvcc])

    def test_round_trip_update_and_check(self):
        # A file of the register-MMA rows alone, then the mmq section added to it: the old text
        # is the new one's prefix, byte for byte.
        out = self.extract("--families", "rmma")
        old = out.read_text()
        self.assertNotIn("family mmq", old)
        (self.root / "old.txt").write_text(old)
        self.extract("--families", "mmq", "--update", str(out))
        new = out.read_text()
        self.assertTrue(new.startswith(old))
        header, sections = kernel_facts.parse_sections(new)
        self.assertEqual(set(sections), {"rmma", "mmq"})
        self.assertEqual(sections["mmq"]["nvcc"], "13.4.92")
        row = sections["mmq"]["rows"][self.MMQ_KEY]
        self.assertEqual(row[:4], (195, 0, 0, 0))
        self.assertTrue(row[4].pipes and row[4].scheduled)
        self.assertEqual(new.count("\nnvcc "), 1)  # the file's nvcc line stays the only one
        _, rows = kernel_facts.parse_snapshot(new)
        self.assertEqual(list(rows), [Snapshot.KEY])
        # A full extract (every family; none of this build's W4A8 kernels) writes the same text.
        full = self.root / "full.txt"
        kernel_facts.main(["extract", "--dump", str(self.root / "usage.txt"), "--sass-dump",
                           str(self.root / "sass.txt"), "--arch", "89", "--nvcc", "13.4.92",
                           "--families", "rmma,mmq", "-o", str(full)])
        self.assertEqual(full.read_text(), new)
        # The section is checked: equal, changed, under another nvcc its set alone.
        self.assertEqual(self.check(out), 0)
        changed = new.replace("mmq 12 32 0 30 195 ", "mmq 12 32 0 30 194 ")
        self.assertNotEqual(changed, new)
        (self.root / "changed.txt").write_text(changed)
        self.assertEqual(self.check(self.root / "changed.txt"), 1)
        other = changed.replace("family_nvcc 13.4.92", "family_nvcc 13.2.86")
        (self.root / "other.txt").write_text(other)
        # The register-MMA rows compared in full, the section by its set alone: not a pass
        # either (#1509), the line names the section.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.check(self.root / "other.txt"), 77)
        self.assertEqual(out.getvalue().splitlines()[-1],
                         "KERNEL FACTS NOT CHECKED: build nvcc 13.4.92, snapshot nvcc 13.2.86 "
                         "(sm_89, sections mmq): resources not compared")
        # A snapshot without the section does not check those kernels.
        self.assertEqual(self.check(self.root / "old.txt"), 0)
        # Malformed sections fail.
        for bad in (new.replace("family_kernels 1", "family_kernels 2"),
                    new + "rmma Bf16Decoder 1 4 1 1 1 0 0 0 48 0 0 1536\n",
                    new.replace("family mmq", "family other"),
                    new + new[new.index("family mmq"):]):
            with self.assertRaises(SystemExit):
                kernel_facts.parse_sections(bad)

    GEMMA4 = "_ZN8ninferno3ops23gemma4_attention_kernelINS0_14Gemma4GeometryILi256ELi8ELi256EEELi2ELi64ELb1ELb0ELb0EEEvNS0_19Gemma4AttentionArgsE"
    GEMMA4_NAME = ("void ninferno::ops::gemma4_attention_kernel<ninferno::ops::Gemma4Geometry<(int)256, "
                   "(int)8, (int)256>, (int)2, (int)64, (bool)1, (bool)0, (bool)0>"
                   "(ninferno::ops::Gemma4AttentionArgs)")
    GEMMA4_KEY = ("attention", 256, 8, 256, 2, 64, 1, 0, 0)

    def test_gemma4_keys(self):
        self.assertEqual(kernel_facts.gemma4_key(self.GEMMA4_NAME), self.GEMMA4_KEY)
        # The kernel of thin_decode.cu has the key of the instance it is launched for.
        self.assertEqual(kernel_facts.gemma4_key(self.GEMMA4_NAME.replace(
            "gemma4_attention_kernel", "gemma4_attention_thin_kernel")), self.GEMMA4_KEY)
        volta = ("void ninferno::ops::detail::(anonymous namespace)::gemma4_volta_decode_tiled_kernel"
                 "<(int)128, (int)16>(ninferno::ops::Gemma4AttentionArgs, int)")
        self.assertEqual(kernel_facts.gemma4_key(volta), ("volta_tiled", 128, 0, 0, 16, 0, 0, 0, 0))
        self.assertEqual(kernel_facts.gemma4_key(volta.replace("_tiled", "")),
                         ("volta", 128, 0, 0, 16, 0, 0, 0, 0))
        # cu++filt's spelling of the anonymous namespace (the snapshots are made with it).
        self.assertEqual(kernel_facts.gemma4_key(volta.replace("(anonymous namespace)", "<unnamed>")),
                         ("volta_tiled", 128, 0, 0, 16, 0, 0, 0, 0))
        self.assertIsNone(kernel_facts.gemma4_key(
            "void ninferno::ops::gemma4_attention_combine_kernel<ninferno::ops::Gemma4Geometry<"
            "(int)256, (int)8, (int)256>, (int)64>(ninferno::ops::Gemma4CombineArgs)"))

    def test_gemma4_section_is_resources_only(self):
        # The gemma4 family (#830) is read for its resources alone: no SASS pass, schema 1's
        # columns in its section, and check compares those.
        dump = Check.DUMP + "\n".join((" Function " + self.MMQ + ":",
                                        "  REG:195 STACK:0 SHARED:0 LOCAL:0",
                                        " Function " + self.GEMMA4 + ":",
                                        "  REG:168 STACK:0 SHARED:16 LOCAL:0", ""))
        (self.root / "usage.txt").write_text(dump)
        names = {self.RMMA: self.RMMA, self.MMQ: self.MMQ_NAME, self.GEMMA4: self.GEMMA4_NAME}
        kernel_facts.demangle = lambda wanted, cuda_bin: {n: names[n] for n in wanted}
        out = self.extract("--families", "rmma")
        self.extract("--families", "gemma4", "--update", str(out))
        text = out.read_text()
        self.assertIn("family gemma4", text)
        self.assertIn("family_columns family kernel D G slice rows Bc partial fp8 chain "
                      "registers stack local shared\n", text)
        self.assertIn("gemma4 attention 256 8 256 2 64 1 0 0 168 0 0 16\n", text)
        _, sections = kernel_facts.parse_sections(text)
        self.assertEqual(sections["gemma4"]["rows"][self.GEMMA4_KEY], (168, 0, 0, 16, None))
        self.assertEqual(self.check(out), 0)
        (self.root / "moved.txt").write_text(text.replace(" 168 0 0 16\n", " 167 0 0 16\n"))
        self.assertEqual(self.check(self.root / "moved.txt"), 1)

    VEC = ("_ZN8ninferno3ops8ggml_mmq6detail12_GLOBAL__N_110vec_kernelIL9ggml_type13ELi4ELi0ELb0ELb1EEEv"
           "NS2_7VecArgsE")
    VEC_NAME = ("void ninferno::ops::ggml_mmq::detail::<unnamed>::vec_kernel<(ggml_type)13, 4, 0, false, "
                "true>(ninferno::ops::ggml_mmq::detail::<unnamed>::VecArgs)")
    VEC_KEY = (13, 4, 0, 0, 1)  # the bounded twin: T 4, the runtime K, ungated

    def test_vec_keys(self):
        self.assertEqual(kernel_facts.vec_key(self.VEC_NAME), self.VEC_KEY)
        other = self.VEC_NAME.replace("<unnamed>", "(anonymous namespace)").replace(
            "(ggml_type)13, 4, 0, false, true", "(ggml_type)12, 8, 5120, true, false")
        self.assertEqual(kernel_facts.vec_key(other), (12, 8, 5120, 1, 0))
        self.assertIsNone(kernel_facts.vec_key(self.MMQ_NAME))
        with self.assertRaises(SystemExit):
            kernel_facts.vec_key(self.VEC_NAME.replace(", true>", ">"))

    VEC_MMA_NAME = ("void ninferno::ops::ggml_mmq::detail::<unnamed>::vec_mma_kernel<(ggml_type)14, true>"
                    "(ninferno::ops::ggml_mmq::detail::<unnamed>::VecArgs, int)")

    def test_vec_mma_keys(self):
        # The few-row MMA tile (#1162): its own section, keyed as the ggml_type and the Gated flag;
        # neither the vec section nor the register-MMA one takes its symbol.
        self.assertEqual(kernel_facts.vec_mma_key(self.VEC_MMA_NAME), (14, 1))
        self.assertEqual(kernel_facts.vec_mma_key(
            self.VEC_MMA_NAME.replace("<unnamed>", "(anonymous namespace)").replace(
                "(ggml_type)14, true", "(ggml_type)12, false")), (12, 0))
        self.assertIsNone(kernel_facts.vec_key(self.VEC_MMA_NAME))
        self.assertIsNone(kernel_facts.vec_mma_key(self.VEC_NAME))
        for f in kernel_facts.FAMILIES.values():
            self.assertEqual(f.needle in self.VEC_MMA_NAME, f.name == "vecmma", f.name)
        with self.assertRaises(SystemExit):
            kernel_facts.vec_mma_key(self.VEC_MMA_NAME.replace(", true>", ">"))

    def test_vec_section_needs_its_loop(self):
        # The vec family (#763) carries its K loop's counts (facts/vec-loop, 24.11): a vec kernel
        # with resources and no SASS is refused, not written as resources alone. Its loop is
        # marked by the dp4a and counted per row and token: a warp holds 2 x T products (a row pair,
        # or a gated row's two sets), so k_iter is 1024 for the runtime-K loop, KS when unrolled.
        dump = Check.DUMP + "\n".join((" Function " + self.VEC + ":",
                                        "  REG:72 STACK:0 SHARED:1024 LOCAL:0", ""))
        (self.root / "usage.txt").write_text(dump)
        names = {self.RMMA: self.RMMA, self.VEC: self.VEC_NAME}
        kernel_facts.demangle = lambda wanted, cuda_bin: {n: names[n] for n in wanted}
        out = self.extract("--families", "rmma")
        with self.assertRaises(SystemExit):
            self.extract("--families", "vec", "--update", str(out))
        vec = kernel_facts.FAMILIES["vec"]
        self.assertTrue(vec.loop)
        self.assertEqual(vec.marker, "IDP")
        self.assertEqual(vec.tiles(self.VEC_KEY), 8)  # T 4: two rows x four tokens

    def test_vec_section_round_trips_and_holds_its_audit(self):
        # Every committed snapshot's vec section parses into its loop counts and renders back to
        # the same bytes; its rows hold the family audit (k_iter 1024 or KS, Q2_K / IQ1_M above
        # it or 0), and no row is of unknown flow: the gated store by selects (#1179) left sm_100 /
        # sm_120a no switch on the lane, whose 216 gated T 3-8 rows had none before.
        import glob
        root = Path(__file__).resolve().parents[1]
        facts = root / "src" / "ops" / "generic" / "data" / "kernel_facts"
        paths = sorted(glob.glob(str(facts / "sm_*.txt"))) + \
            sorted(glob.glob(str(facts / "windows" / "sm_*.txt")))
        self.assertTrue(paths)
        for path in paths:
            text = open(path).read()
            _, secs = kernel_facts.split_sections(text)
            _, parsed = kernel_facts.parse_sections(text)
            v = parsed["vec"]
            self.assertEqual(kernel_facts.render_section("vec", v["rows"], v["nvcc"]), secs["vec"],
                             path)
            lines = kernel_facts.family_audit("vec", v["rows"])
            self.assertEqual([l for l in lines if "unknown flow" not in l], [], path)
            self.assertEqual(sum("unknown flow" in l for l in lines), 0, path)
            q4k = v["rows"].get((12, 4, 0, 0, 0))
            self.assertIsNotNone(q4k, path)
            self.assertEqual(q4k[4].k_iter, 1024, path)
            self.assertEqual(v["rows"][(12, 4, 17408, 0, 0)][4].k_iter, 17408, path)


class SassUnstable(unittest.TestCase):
    # #968: every pre-quantized nt = 8 R8 row is held to its resources; another nt, a row that is
    # not pre-quantized, or another family is not.
    def test_pre_quantized_nt8_r8_rows_only(self):
        self.assertTrue(kernel_facts.sass_unstable("r8", ("W4a8Ggml32<2>", 4, 2, 8, 0, 1)))
        self.assertTrue(kernel_facts.sass_unstable("r8", ("W4a8Ggml32<2>", 4, 2, 8, 1, 1)))
        self.assertTrue(kernel_facts.sass_unstable("r8", ("W4a8U4ZpG<64>", 4, 2, 8, 1, 1)))
        self.assertFalse(kernel_facts.sass_unstable("r8", ("W4a8U4ZpG<64>", 4, 2, 4, 1, 1)))
        self.assertFalse(kernel_facts.sass_unstable("r8", ("W4a8U4ZpG<64>", 4, 2, 8, 1, 0)))
        self.assertFalse(kernel_facts.sass_unstable("mmq", ("W4a8Ggml32<2>", 4, 2, 8, 0, 1)))

    def test_check_section_holds_them_to_their_resources(self):
        # The check itself: a held row whose loop counts moved passes; the same row with a
        # resource moved fails; a row the law reads (nt = 1) with its counts moved fails.
        import types
        args = types.SimpleNamespace(expected="sm_89.txt", nvcc="13.4.92", binary="serve",
                                     dump=None, show=10)
        before, after = sc.LoopCounts(), sc.LoopCounts()
        before.total, after.total = 1547, 1549
        held, read = ("W4a8Ggml32<2>", 4, 2, 8, 1, 1), ("W4a8Ggml32<2>", 4, 2, 1, 1, 0)

        def check(key, expected, got):
            section = {"rows": {key: expected}, "nvcc": "13.4.92"}
            with contextlib.redirect_stdout(io.StringIO()):
                return kernel_facts.check_section(args, "r8", section, {key: got}, False, True, "89")

        self.assertEqual(check(held, (158, 0, 0, 0, before), (158, 0, 0, 0, after)), 0)
        self.assertEqual(check(held, (158, 0, 0, 0, before), (159, 0, 0, 0, after)), 1)
        self.assertEqual(check(read, (158, 0, 0, 0, before), (158, 0, 0, 0, after)), 1)



class RegisterAllocations(unittest.TestCase):
    # #968: a row ptxas allocates either way from one source (sm_70's mmq rows, sm_80's r8 rows)
    # passes at any counted register count, with its loop counts moved; an uncounted count, another
    # resource moved, another arch or a row not listed fails.
    def test_check_section_accepts_the_counted_allocations_only(self):
        import types
        args = types.SimpleNamespace(expected="sm_89.txt", nvcc="13.4.92", binary="serve",
                                     dump=None, show=10)
        table = kernel_facts.REGISTER_ALLOCATIONS["mmq"]
        self.assertTrue(table, "no counted allocation")
        arch = sorted(table)[0]
        key, counts = sorted(table[arch].items())[0]
        self.assertGreaterEqual(len(counts), 2)
        lo, hi = min(counts), max(counts)
        before, after = sc.LoopCounts(), sc.LoopCounts()
        before.total, after.total = 1200, 1212

        def check(k, expected, got, at=arch):
            section = {"rows": {k: expected}, "nvcc": "13.4.92"}
            with contextlib.redirect_stdout(io.StringIO()):
                return kernel_facts.check_section(args, "mmq", section, {k: got}, False,
                                                  True, at)

        self.assertEqual(check(key, (lo, 0, 0, 0, before), (hi, 0, 0, 0, after)), 0)
        self.assertEqual(check(key, (hi, 0, 0, 0, before), (lo, 0, 0, 0, before)), 0)
        uncounted = next(r for r in range(hi + 1, 256) if r not in counts)
        self.assertEqual(check(key, (lo, 0, 0, 0, before), (uncounted, 0, 0, 0, before)), 1)
        self.assertEqual(check(key, (lo, 0, 0, 0, before), (hi, 0, 0, 16, before)), 1)
        self.assertEqual(check(key, (lo, 0, 0, 0, before), (hi, 0, 0, 0, before), "999"), 1)
        listed = {k for rows in table.values() for k in rows}
        unlisted = next((2, j, 0, 30) for j in (16, 32, 64, 128) if (2, j, 0, 30) not in listed)
        self.assertEqual(check(unlisted, (lo, 0, 0, 0, before), (hi, 0, 0, 0, before)), 1)

    def test_extract_keeps_the_sections_allocation(self):
        table = kernel_facts.REGISTER_ALLOCATIONS["mmq"]
        arch = sorted(table)[0]
        key, counts = sorted(table[arch].items())[0]
        lo, hi = min(counts), max(counts)
        a, b = sc.LoopCounts(), sc.LoopCounts()
        a.total, b.total = 1200, 1212
        other = (12, 32, 0, 30)
        old = {key: (lo, 0, 0, 0, a), other: (90, 0, 0, 0, a)}
        new = {key: (hi, 0, 0, 0, b), other: (91, 0, 0, 0, b)}
        kept = kernel_facts.keep_allocations("mmq", arch, old, new)
        self.assertEqual(kept[key], old[key])
        self.assertEqual(kept[other], new[other])
        moved = {key: (hi, 0, 0, 16, b)}
        self.assertEqual(kernel_facts.keep_allocations("mmq", arch, old, moved), moved)
        self.assertEqual(kernel_facts.keep_allocations("mmq", "999", old, new), new)
        # One register count, other loop counts: another schedule ptxas makes at that count
        # (#1226), kept as the section has it (no flip).
        same = {key: (lo, 0, 0, 0, b)}
        self.assertEqual(kernel_facts.keep_allocations("mmq", arch, old, same), {key: old[key]})
        # extract --no-sass: the build's rows carry no loop; none is kept, so none mixes schemas.
        bare = {key: (hi, 0, 0, 0, None), other: (91, 0, 0, 0, None)}
        self.assertEqual(kernel_facts.keep_allocations("mmq", arch, old, bare), bare)
        kernel_facts.render_section("mmq", bare, "13.4.92")

    def test_two_schedules_at_one_count_pass_where_counted(self):
        # #1226: ptxas makes two schedules at one count of the counted rows too: another loop at a
        # counted count passes check on every counted row; the same at a row not counted, at a count
        # not counted, or with another resource fails.
        import types
        args = types.SimpleNamespace(expected="sm_89.txt", nvcc="13.4.92", binary="serve",
                                     dump=None, show=10)
        a, b = sc.LoopCounts(), sc.LoopCounts()
        a.total, b.total = 1086, 734

        def check(k, at, regs, spill=0):
            section = {"rows": {k: (regs, 0, 0, 0, a)}, "nvcc": "13.4.92"}
            with contextlib.redirect_stdout(io.StringIO()):
                return kernel_facts.check_section(args, "mmq", section,
                                                  {k: (regs, spill, 0, 0, b)}, False, True, at)

        for at, rows in kernel_facts.REGISTER_ALLOCATIONS["mmq"].items():
            for key, allowed in rows.items():
                for regs in allowed:
                    self.assertEqual(check(key, at, regs), 0, (at, key, regs))
                self.assertEqual(check(key, at, max(allowed) + 1), 1, (at, key))
                self.assertEqual(check(key, at, min(allowed), spill=8), 1, (at, key))
        key = (2, 16, 0, 30)
        self.assertNotIn(key, kernel_facts.REGISTER_ALLOCATIONS["mmq"].get("75", {}))
        self.assertEqual(check(key, "75", 96), 1)
        # extract --update keeps the section's row at one count and at another (no flip).
        old, same = {key: (96, 0, 0, 0, a)}, {key: (96, 0, 0, 0, b)}
        self.assertEqual(kernel_facts.keep_allocations("mmq", "70", old, same), old)
        self.assertEqual(kernel_facts.keep_allocations("mmq", "70", old, {key: (95, 0, 0, 0, b)}),
                         old)

    def test_a_section_of_other_columns_keeps_nothing(self):
        data = (Path(__file__).resolve().parents[1] / "src" / "ops" / "generic" / "data" /
                "kernel_facts")
        arch = sorted(kernel_facts.REGISTER_ALLOCATIONS["r8"])[0]
        _, sections = kernel_facts.split_sections((data / f"sm_{arch}.txt").read_text())
        section = sections["r8"]
        self.assertTrue(kernel_facts.section_rows_to_keep("r8", section))
        old = "\n".join(line + " 0" if line.startswith(("family_columns", "r8 ")) else line
                        for line in section.splitlines()) + "\n"
        self.assertEqual(kernel_facts.section_rows_to_keep("r8", old), {})
        stale = section.replace("family_kernels ", "family_kernels 1", 1)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(kernel_facts.section_rows_to_keep("r8", stale), {})

    def test_every_counted_row_is_a_committed_row(self):
        # The table's keys spell the parsed keys (FAMILIES[family].parse_key, every family the
        # table lists): each names a row of its arch's committed snapshot, whose registers are
        # among the counted ones.
        data = os.path.join(Path(__file__).resolve().parents[1], "src", "ops", "generic", "data", "kernel_facts")
        for family, archs in kernel_facts.REGISTER_ALLOCATIONS.items():
            for arch, rows in archs.items():
                with open(os.path.join(data, f"sm_{arch}.txt")) as f:
                    _, sections = kernel_facts.parse_sections(f.read())
                committed = sections[family]["rows"]
                for key, counts in rows.items():
                    self.assertTrue(counts, (family, arch, key))
                    self.assertIn(key, committed, (family, arch, key))
                    self.assertIn(committed[key][0], counts, (family, arch, key))

    def test_r8_allocation_passes_check(self):
        # #968: sm_80's r8 W4a8U4ZpG<64> 4 2 8 1 1 came out with 160 registers in full builds and 162
        # in a KFF_FAMILIES=r8 build (REGISTER_ALLOCATIONS' comment); the committed row (162) and a
        # build at 160 pass, 158 fails.
        import types
        args = types.SimpleNamespace(expected="sm_80.txt", nvcc="13.4.92", binary="serve",
                                     dump=None, show=10)
        key = ("W4a8U4ZpG<64>", 4, 2, 8, 1, 1)
        self.assertEqual(kernel_facts.REGISTER_ALLOCATIONS["r8"]["80"][key], (160, 162))
        a, b = sc.LoopCounts(), sc.LoopCounts()
        a.total, b.total = 1641, 1637

        def check(expected, got):
            section = {"rows": {key: expected}, "nvcc": "13.4.92"}
            with contextlib.redirect_stdout(io.StringIO()):
                return kernel_facts.check_section(args, "r8", section, {key: got}, False, True,
                                                  "80")

        self.assertEqual(check((162, 0, 0, 0, a), (160, 0, 0, 0, b)), 0)
        self.assertEqual(check((162, 0, 0, 0, a), (162, 0, 0, 0, b)), 0)  # sass_unstable
        self.assertEqual(check((162, 0, 0, 0, a), (158, 0, 0, 0, b)), 1)
        self.assertEqual(check((162, 0, 0, 0, a), (160, 0, 0, 16, b)), 1)

    def test_r8_extract_keeps_the_committed_allocation(self):
        # extract --update over sm_80: a build at 160 keeps the committed 162 row whole; a build
        # at 162 with other loop counts, another arch, or another resource writes the build's row.
        key = ("W4a8U4ZpG<64>", 4, 2, 8, 1, 1)
        a, b = sc.LoopCounts(), sc.LoopCounts()
        a.total, b.total = 1641, 1637
        old = {key: (162, 0, 0, 0, a)}
        self.assertEqual(kernel_facts.keep_allocations("r8", "80", old, {key: (160, 0, 0, 0, b)}),
                         old)
        # The same count, other loop counts: kept (#1226); another arch or another resource: written.
        self.assertEqual(kernel_facts.keep_allocations("r8", "80", old, {key: (162, 0, 0, 0, b)}),
                         old)
        for arch, new in (("86", {key: (160, 0, 0, 0, b)}), ("80", {key: (160, 0, 0, 16, b)})):
            self.assertEqual(kernel_facts.keep_allocations("r8", arch, old, new), new, arch)

    def test_sm70_relocations_read_for_the_emulated_mma_families(self):
        # #762: rmma and w4a8 loops call the emulated MMA on sm_70, and a per-family
        # extraction of any of them reads the relocations; the dp4a families, i8 (no sm_70
        # kernel) and the resources-only ones need none, so their sm_70 extraction neither reads nor refuses.
        def keys(*families):
            return {f"k{i}": (f, ()) for i, f in enumerate(families)}
        for f in (kernel_facts.FAMILY, "w4a8"):
            self.assertTrue(kernel_facts.calls_emulated_mma(keys(f)), f)
        for f in ("r8", "i8", "mmq", "vec", "gemma4"):
            self.assertFalse(kernel_facts.calls_emulated_mma(keys(f)), f)
        self.assertTrue(kernel_facts.calls_emulated_mma(keys("r8", "w4a8")))
        popen = kernel_facts.subprocess.Popen

        def no_run(*args, **kwargs):
            raise AssertionError("cuobjdump run for a family that needs no relocations")
        kernel_facts.subprocess.Popen = no_run
        try:
            self.assertIsNone(kernel_facts.emulated_calls("b", None, "70", keys("r8", "vec")))
            self.assertIsNone(kernel_facts.emulated_calls("b", None, "86", keys("w4a8")))
            self.assertIsNone(kernel_facts.emulated_calls("b", None, "70", keys("w4a8"),
                                                          sass_dump="d"))
        finally:
            kernel_facts.subprocess.Popen = popen


class PeDeviceCode(unittest.TestCase):
    """The check's stamp key reads a Windows engine's device code from its PE sections: the
    eight-character .nv_fatb and __nv_rel, each its virtual size of bytes, not .nvFatBi (the
    images' addresses) and not the code around them, so a rebuild that only moves the version
    string keeps the key."""

    @staticmethod
    def pe(sections):
        """A minimal PE file: a DOS header pointing at the PE signature, a COFF header with no
        optional header, the section table, then each section's raw bytes padded to 16."""
        import struct
        table_at = 64 + 24
        data_at = table_at + 40 * len(sections)
        head = bytearray(b"MZ" + bytes(58) + struct.pack("<I", 64))
        head += b"PE\0\0" + struct.pack("<HHIIIHH", 0x8664, len(sections), 0, 0, 0, 0, 0)
        table, data = bytearray(), bytearray()
        for name, payload in sections:
            raw = payload + bytes(-len(payload) % 16)
            table += struct.pack("<8sIIIIIIHHI", name, len(payload), 0, len(raw),
                                 data_at + len(data), 0, 0, 0, 0, 0)
            data += raw
        return bytes(head + table + data)

    def key_of(self, blob):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ninferno-serve.exe")
            Path(path).write_bytes(blob)
            return kernel_facts.device_code(path)

    def test_fatbin_sections_only(self):
        code = self.key_of(self.pe([(b".text", b"version 1"), (b".nv_fatb", b"FATBIN"),
                                    (b".nvFatBi", b"addresses"), (b"__nv_rel", b"REL")]))
        self.assertEqual(code, b".nv_fatb\0FATBIN__nv_rel\0REL")

    def test_version_string_keeps_the_key(self):
        old = self.key_of(self.pe([(b".rdata", b"NInferno bc3cd8081"), (b".nv_fatb", b"K")]))
        new = self.key_of(self.pe([(b".rdata", b"NInferno 0.1.0-beta.1"), (b".nv_fatb", b"K")]))
        self.assertEqual(old, new)
        self.assertNotEqual(old, self.key_of(self.pe([(b".nv_fatb", b"L")])))

    def test_not_pe(self):
        self.assertIsNone(self.key_of(b"MZ" + bytes(100)))
        self.assertIsNone(self.key_of(self.pe([(b".text", b"no device code")])))


if __name__ == "__main__":
    unittest.main()
