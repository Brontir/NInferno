"""Instruction counts of a kernel's K loop, read off its SASS (#613 PR-3). No GPU.

The register-MMA kernel (generic_gemm.cuh, rmma_kernel) spends its time in one loop: the
double-buffered K loop whose body fetches the next K step's weights and activations while the
tensor cores consume the current one (`for (step ...; step += 2 * WK)`: two K steps per
iteration, a `break` between them for an odd count). The price wants what one iteration issues,
per pipe: the counts are the same on every card of an architecture and nearly the same across
architectures (the 05.11 census found the per-MMA counts of the 5070 Ti and the 5090 equal),
while the cycles each pipe takes are the card's facts.

How the loop is found (`loop_counts`):
1. The function's instructions are parsed from `cuobjdump -sass` text: offset, guard predicate,
   opcode, operands. A branch's target is the trailing hex offset of its operands.
2. Basic blocks and their edges: a block ends at a branch (BRA, BRA.U, BRA.DIV, BRA.CONV), an
   EXIT or a RET; a guarded or predicated branch also falls through (one on PT / UPT does not,
   one on !PT is never taken), so do BRA.DIV and BRA.CONV (whose fall-through, the emulation a
   converged warp skips, the counted iteration does not take); CALL falls through (the callee
   is outside the loop's count, see below); an indirect branch (BRX, JMX, their uniform forms)
   makes the control flow unknown and the counts `loops 0`. Blocks the entry does not reach (a
   callee, the trailing self-branch) take no part.
3. Dominators over the blocks; a back edge is an edge into a block that dominates its source;
   the natural loop of a back edge is its header plus every block that reaches the source
   without passing the header; back edges to one header are one loop.
4. The K loop is the innermost loop holding tensor-core MMAs (HMMA, IMMA, QMMA, ...): the one
   whose body holds MMAs and no MMA-bearing loop inside it. Where the build has no MMA at all
   (the sm_70 build multiplies with FFMAs, NINFERNO_FMA_MMA) the innermost loop holding FFMAs
   stands in. A CALL to the sm_70 build's emulated int8 MMA (mma_s8_dp4a_call<N>, EMULATED_MMA
   below), or to its emulated BF16 / F16 MMA (mma_bf16_fma_call, mma_f16_fma_call), is that
   MMA. Several such loops (the compiler kept two versions of the body) are reported by their
   number, and the one whose iteration is heaviest (step 5) is counted.
5. One iteration executes one path through the body, from the header to a block that branches
   back to it. The counts are those of the heaviest path (the most MMAs, then the most
   instructions; `longest_iteration`): the full iteration, which fetches both slots and loads
   every row (the guards skip only rows past the call's end and the last fetches), with the
   longest of the compiler's alternative versions of a step where it kept several (the
   group-tail path of the 32-value formats: the same MMAs and loads, a few more checks; on Volta
   the path whose calls to the emulated MMA are the most, as item 4 counts them). Predicated
   instructions count: they issue. A CALL's callee (a slow path) is not counted; an MMA-free loop
   nested in the body counts once.

What is counted per iteration (`LoopCounts`): the MMAs and their shape; of them the min-term
MMAs, whose A operand is a register holding the 1.0 pair (0x3f803f80 BF16, 0x3c003c00 F16: the
activation sums of a Q4_K / Q5_K / Q4_1 / Q5_1 group, mma_step), followed through the function in
address order; the loads and stores by space, with the bytes a warp moves (32 lanes times the
access width; LDG global, LD generic, LDGSTS the asynchronous global-to-shared copy, LDS, LDSM
and STS shared, LDL and STL local, the spills); SHFL; the integer and the floating-point ALU
instructions; the uniform-datapath instructions; the rest (branches, barriers, convergence,
constant loads, global stores, NOP); and the total. `k_iter`, the K values one iteration covers
per warp, follows from the weight MMAs (the min-term ones advance no K): the sum of m*n*k over
them, divided by the 16x8 tile and the tiles the warp holds (m_tiles * n_tiles * row sets). It
is 0 where there is no tensor MMA, a weight MMA's shape is unknown, or the sum is not a whole
number of K; it equals 2 * 4 * kRun of the decoder where the loop was found right, which
`kernel_facts.py extract` checks across every row of a decoder. The pipe counts (PIPE_FIELDS:
I2F, I2FP, FFMA, FMUL, FADD, IMAD, BAR of the same iteration) split the classes by the pipe an
instruction issues to; the kernel families after the register-MMA one carry them (#785).

The static schedule (schema 4, #613 PR-C; `Control`, `schedule_counts`). From sm_70 on every
instruction is 128 bits, and cuobjdump prints them as two 64-bit words, the low one on the
instruction's line and the high one alone on the next. Bits 41-57 of the high word (105-121 of the
instruction) are the control code ptxas writes for the warp scheduler: the stall count (41-44,
the clocks the warp waits before it issues its next instruction), the yield flag (45), the
scoreboard the instruction sets when its result is written (46-48) and when its sources have
been read (49-51; 7 sets none), and the mask of scoreboards it waits on before it issues (52-57);
58-61 are the operand-reuse flags. The layout is the public one of the reverse-engineered
assemblers and of the microbenchmark papers (CuAssembler, CuAsm/CuSMVersion.py and
CuControlCode.py: the control code at bit 64 + 41 of the 128-bit word, stall 0x0000f, yield 0x10,
write barrier 0xe0, read barrier 0x700, wait mask 0x1f800; Jia et al., "Dissecting the NVIDIA
Volta GPU Architecture via Microbenchmarking", 2018, section 2.2). Per kernel, over the counted
iteration: the sum of the stall counts (`stall_sum`, the clocks one warp alone needs to issue the
iteration when no scoreboard holds it; at least one per instruction), the instructions that wait
on a scoreboard (`sb_waits`, a variable-latency result or a source release the warp cannot hide
alone), and of them those waiting on a local load's result (`sb_waits_local`: a scoreboard whose
pending writers since its last wait include an LDL, the iteration walked twice so that a load of
the previous iteration reaches a wait at the top); and the code outside the K loop, which a warp
runs once (the prologue, the first fetch, the split-K reduce, the epilogue): every instruction the
entry reaches outside the loop's blocks (`outside_total`, a static count: each of the
alternatives counts, a callee does not), their stall sum (`outside_stall`), their scoreboard
waits (`outside_waits`) and their CTA barriers (`outside_bar`). A DEPBAR's wait on the copy
counter is in its operand, not in the mask, and is not counted as a wait.
"""

import re
from collections import Counter

# An instruction's text to its semicolon, without the notes on its schedule that the cuobjdump of
# CUDA 12.8 prints with sm_120's (`BRA 0x420  &req={2,0}  ?trans5;`).
INSTRUCTION = re.compile(
    r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;&?]*)(?:[&?][^;]*)?;")
FUNCTION = re.compile(r"Function : (\S+)")
# sm_70 builds the int8 MMA from dp4a in a __noinline__ function (src/ops/common/mma.cuh,
# mma_s8_dp4a_call<kChunks>: <8> stands for one m16n8k32, <4> for one m16n8k16), so the kernel's
# loop holds a CALL to it, not an IMMA (#787). Such a call is counted as that IMMA. cuobjdump
# -sass prints the call unresolved (CALL.ABS.NOINC 0x0, a relocation): its target is read from the
# image's relocations (`cuobjdump -elf`, relocation_calls), or from the operand where the
# disassembly names it (nvdisasm).
# Its BF16 and F16 products are __noinline__ too (mma_bf16_fma_call, mma_f16_fma_call: one
# m16n8k16 each, FP32 FMAs over warp shuffles inside the callee), so the K loop of a register-MMA
# kernel of BF16 or FP8 codes holds their CALLs and no FFMA (#762): such a call counts as that HMMA.
EMULATED_MMA = re.compile(r"mma_s8_dp4a_callILi(\d+)E|mma_(bf16|f16)_fma_callE")
EMULATED_SHAPES = {"8": "IMMA.16832.S8.S8.EMU", "4": "IMMA.16816.S8.S8.EMU",
                   "bf16": "HMMA.16816.F32.BF16.EMU", "f16": "HMMA.16816.F32.EMU"}


def emulated_kind(match):
    """The EMULATED_SHAPES key of an EMULATED_MMA match: the int8 call's chunk count, or the
    16-bit call's type."""
    return match.group(1) or match.group(2)
TARGET = re.compile(r"0x([0-9a-f]+)\s*$")
# The second line of a 128-bit instruction: its high 64-bit word alone in a comment.
HIGH_WORD = re.compile(r"^\s*/\*\s*0x([0-9a-f]{16})\s*\*/\s*$")
REGISTER = re.compile(r"^(U?R)(\d+)")

MMA_OPCODES = ("HMMA", "IMMA", "QMMA", "OMMA", "DMMA", "BMMA")
# m, n, k of an MMA shape as the opcode spells it (HMMA.16816.F32.BF16 is m16n8k16). One SASS
# instruction each: on sm_70 ptxas lowers one PTX mma.sync.m8n8k4 (four 8x8x4 products) to four
# HMMA.884 STEPs, so each STEP counts once as an 8x8x4 product, and the `mma` count of a Volta loop
# is four per mma.sync. The ISA facts' MMA cycles are per mma.sync (src/core/data/isa_facts.json);
# a price of this count divides them by the row's `sass_per_mma`, which isa_probe.py run reads
# from this table and checks against the shape's flops.
MMA_SHAPES = {
    "16816": (16, 8, 16),
    "1688": (16, 8, 8),
    "1684": (16, 8, 4),
    "884": (8, 8, 4),
    "16832": (16, 8, 32),
    "8816": (8, 8, 16),
    "16864": (16, 8, 64),
}
ONES = ("0x3f803f80", "0x3c003c00")
# The same pairs as HFMA2 spells them when it materialises a constant (two f16 halves: 0x3f80 is
# 1.875, 0x3c00 is 1).
ONES_HALVES = (("1.875", "1.875"), ("1", "1"))
INT_ALU = {
    "IADD", "IADD3", "IADD32I", "IMAD", "IMUL", "IMNMX", "ISETP", "LOP", "LOP3", "LOP32I", "LEA",
    "SHF", "SHL", "SHR", "PRMT", "SEL", "POPC", "FLO", "BFE", "BFI", "IABS", "INEG", "ICMP",
    "I2I", "I2IP", "ISCADD", "VABSDIFF", "VIMNMX", "VIADD", "VIADDMNMX", "IDP", "IDP4A", "MOV",
    "MOV32I", "P2R", "R2P", "PLOP3", "BMSK", "SGXT", "BREV",
}
FP_ALU = {
    "FFMA", "FFMA32I", "FMUL", "FMUL32I", "FADD", "FADD32I", "FMNMX", "FSETP", "FSEL", "FSET",
    "FCHK", "FRND", "MUFU", "F2F", "F2FP", "F2I", "I2F", "I2FP", "HADD2", "HMUL2", "HFMA2",
    "HSETP2", "HSET2", "HMNMX2", "FSWZADD", "DADD", "DMUL", "DFMA", "DSETP", "FFMA2", "FMUL2",
    "FADD2", "FMNMX2", "HADD2_32I", "HFMA2_32I",
}
LOADS = {"LDG": "ldg", "LD": "ld", "LDGSTS": "ldgsts", "LDS": "lds", "LDSM": "lds", "STS": "sts",
         "LDL": "local", "STL": "local"}
WIDTHS = ((".256", 32), (".128", 16), (".64", 8), (".U8", 1), (".S8", 1), (".U16", 2), (".S16", 2))

COUNT_FIELDS = ("mma", "mma_ones", "ldg", "ldg_bytes", "ld", "ld_bytes", "ldgsts",
                "ldgsts_bytes", "lds", "lds_bytes", "sts", "sts_bytes", "local", "local_bytes",
                "shfl", "int", "fp", "uniform", "other", "total")
# The static schedule's columns (schema 4), from the control codes (module docstring).
SCHEDULE_FIELDS = ("stall_sum", "sb_waits", "sb_waits_local", "outside_total", "outside_stall",
                   "outside_waits", "outside_bar")
# The snapshot's columns for these facts, in order: the loop's counts (schema 2), then the
# schedule (schema 4).
LOOP_COLUMNS = ("loops", "k_iter", "mma", "mma_ones", "mma_shape") + COUNT_FIELDS[2:]
COLUMNS = LOOP_COLUMNS + SCHEDULE_FIELDS
# The pipe counts (#785): the instructions of the counted iteration that the coarse classes above
# lump together but that issue to different pipes, by base opcode. I2F the conversion on the
# multi-function path (I2F.F32.S32 ...; Turing's int-to-float), I2FP the one on the ALU (sm_86 on),
# FFMA / FMUL / FADD the FP32 pipe's (their 32I forms too), IMAD the integer multiply-add (every
# IMAD form, IMAD.MOV and IMAD.WIDE included), BAR the CTA barriers (BAR.SYNC, BAR.ARV, BAR.RED).
# Written only for the kernel families whose snapshot columns name them (kernel_facts.py
# FAMILIES), never for the register-MMA rows, whose columns stay those of schema 4.
PIPE_OPCODES = {
    "i2f": ("I2F",),
    "i2fp": ("I2FP",),
    "ffma": ("FFMA", "FFMA32I"),
    "fmul": ("FMUL", "FMUL32I"),
    "fadd": ("FADD", "FADD32I"),
    "imad": ("IMAD",),
    "bar": ("BAR",),
}
PIPE_FIELDS = tuple(PIPE_OPCODES)
# The iteration's scoreboard waits by what they wait for (#613 PR-5), written beside the pipe
# counts: a wait on a scoreboard a global load (LDG, LD) set since its last wait, and a wait on
# one a shared load (LDS, LDSM) set where no global load is pending on the scoreboards it waits
# on; the iteration walked twice as for sb_waits_local. Recorded for the chain law's overlap form
# (#973, v2 a): the counted unit today (src/ops/generic/mmq_unit.cpp) reads sb_waits_shared (its
# chain, at the shared latency) but not sb_waits_global: its load phase prices one dram_latency.w1
# whatever that count.
WAIT_FIELDS = ("sb_waits_global", "sb_waits_shared")
# The mmq and w4a8 sections' columns after the schedule (Family.pipes and Family.waits).
SECTION_FIELDS = PIPE_FIELDS + WAIT_FIELDS
# The global loads the K loop keeps in flight a lane (#1185), after the wait classes: the most at
# once and the most bytes they hold (peak_loads_in_flight over the iteration walked twice, the
# second counted). A warp's loads in flight times the warps an SM holds are the bytes an SM keeps
# in flight, which the DRAM law prices; ptxas's register budget sets both.
INFLIGHT_FIELDS = ("ldg_peak", "ldg_peak_bytes")
# The register-MMA rows' weight loads in flight a lane (#1196), after the schedule: the same count
# over the K loop's streamed loads only (LDG .EF, the decoders' ld.global.cs; the activations
# load cached, out of L1 and L2). Times 32 lanes, a warp's weight bytes in flight; over the warp's
# rows and its CTA's K-interleaved warps, the contiguous run of a weight row in flight. Then the
# waits of the iteration that expose a global load's latency, one per generation of global loads
# (global_waits' rule; the ggml decoders' weight loads are plain LDG, and an activation load of a
# trip shares its generation with the weights), and the static stall clocks from each such
# generation's first load to its wait, summed (weight_wait_gaps): what of the DRAM latency the
# warp's own schedule covers (#1291 step 3, the round law: a wait exposes max(0, L - gap)). Last,
# the DRAM latencies a lone warp waits for one after another in the iteration, in hundredths
# (weight_chain; the queue law, #1310). The snapshots written before it lack that one
# (STREAM_FIELDS_5).
STREAM_FIELDS = ("wldg_peak", "wldg_peak_bytes", "wglb_waits", "wglb_gap", "wldg_chain")
STREAM_FIELDS_5 = STREAM_FIELDS[:-1]
# A second counted loop (#613 PR-10): the R8 decode kernels quantize the activation into shared
# memory in a loop of their own before the dp4a loop, one 32-value block per thread and pass. Its
# counts follow the pipe counts, prefixed pro_: the loops found (0 where the kernel reads a
# quantized activation), and of one iteration the instructions, the integer and float ALU work,
# the global bytes it loads and the shared bytes it stores (per warp), and its stall sum.
# After them, the waits that expose a global load's latency (#613 PR-10, the law's latency term):
# an instruction whose wait mask names a scoreboard with a global load (LDG, LD) pending since
# that scoreboard's last wait, in the dp4a loop's iteration (walked twice, the second counted, as
# the local waits), outside it, and in one iteration of the quantizer's loop.
PROLOGUE_FIELDS = ("pro_loops", "pro_total", "pro_int", "pro_fp", "pro_ldg_bytes",
                   "pro_sts_bytes", "pro_stall", "glb_waits", "outside_glb_waits", "pro_glb_waits")
PROLOGUE_OF = {"pro_loops": "loops", "pro_total": "total", "pro_int": "int", "pro_fp": "fp",
               "pro_ldg_bytes": "ldg_bytes", "pro_sts_bytes": "sts_bytes",
               "pro_stall": "stall_sum", "pro_glb_waits": "glb_waits"}
# The producer warps' loop of the w4a8 producer-warp tile (#613 PR-6, #978): w4a8_ws_kernel's
# MMA warps' K loop is the counted loop; its producer warps run a loop of their own (copy the
# activation tile, decode the weight tile into the ring, arrive at the stage's barrier) that
# holds a CTA barrier (BAR) and no MMA. Its counts follow the wait classes, prefixed prod_: the
# loops found (0 on the classic tile, whose only BAR loop holds the MMAs), and of one iteration
# the instructions, the stall sum, the scoreboard waits and of them those on a global and on a
# shared load (WAIT_FIELDS' rule), and the integer ALU work.
PRODUCER_FIELDS = ("prod_loops", "prod_total", "prod_stall", "prod_sb_waits", "prod_glb_waits",
                   "prod_shd_waits", "prod_int")
PRODUCER_OF = {"prod_loops": "loops", "prod_total": "total", "prod_stall": "stall_sum",
               "prod_sb_waits": "sb_waits", "prod_glb_waits": "sb_waits_global",
               "prod_shd_waits": "sb_waits_shared", "prod_int": "int"}
GLOBAL_LOADS = ("LDG", "LD")
PIPE_OF = {opcode: field for field, opcodes in PIPE_OPCODES.items() for opcode in opcodes}
NO_BARRIER = 7


class Control:
    """The control code of one sm_70+ instruction, from its high 64-bit word (module docstring)."""

    __slots__ = ("stall", "yield_flag", "write_barrier", "read_barrier", "wait_mask", "reuse")

    def __init__(self, high_word):
        code = high_word >> 41
        self.stall = code & 0xF
        self.yield_flag = (code >> 4) & 1
        self.write_barrier = (code >> 5) & 7
        self.read_barrier = (code >> 8) & 7
        self.wait_mask = (code >> 11) & 0x3F
        self.reuse = (code >> 17) & 0xF

    def fields(self):
        return (self.stall, self.yield_flag, self.write_barrier, self.read_barrier,
                self.wait_mask, self.reuse)


def relocation_calls(lines):
    """{function: {offset: symbol}} from `cuobjdump -elf` text: the relocations of each
    `.rel.text.<function>` section (offset, symbol, type), where a call's target is recorded in a
    linked image whose SASS prints it as 0x0.

    A function built in several units has a section in each image (#1014), and the sections are
    merged per function (the union of their offsets). The callee is internal-linkage, so each unit
    spells it with its own prefix; what must agree at a shared offset is what iter_functions reads
    from it: the emulated MMA's chunk count, or no emulated MMA. Two sections that disagree raise
    ValueError; where they agree, the first spelling is kept. The merge is not keyed by image: the
    SASS is read in batches of `-fun` calls, each printing every image's header, so an image's
    ordinal there does not line up with its ordinal here. An offset relocated in one section only
    applies to every copy of the function; copies of different layouts show up as extract_counts'
    "disassembled twice ... different loops" failure when that changes a copy's counts."""
    def meaning(symbol):
        m = EMULATED_MMA.search(symbol)
        return emulated_kind(m) if m else None

    out, current, name = {}, None, None
    for line in lines:
        if line.startswith(".section"):
            m = re.match(r"\.section\s+\.rel\.text\.(\S+)", line)
            name = m.group(1) if m else None
            current = out.setdefault(name, {}) if m else None
            continue
        if current is None:
            continue
        m = re.match(r"\s*0x([0-9a-f]+)\s+(\S+)\s+R_CUDA_", line)
        if m:
            offset, symbol = int(m.group(1), 16), m.group(2)
            if offset in current:
                if meaning(current[offset]) != meaning(symbol):
                    raise ValueError(f"{name}: offset 0x{offset:x} relocates to {current[offset]} "
                                     f"and to {symbol} in two .rel.text sections")
                continue
            current[offset] = symbol
    return out


def iter_functions(lines, wanted=None, calls=None):
    """(mangled name, [(offset, guarded, opcode, operands, high word)]) for each Function block
    of `cuobjdump -sass` text (an iterable of lines), as the text is read; the high word is the
    128-bit instruction's upper half printed on the next line (the control code), None where the
    text has none. `wanted(name)` selects the functions parsed, the others are skipped line by
    line. `calls` (relocation_calls) names the target of a call the text prints as an address."""
    name, body = None, None
    for line in lines:
        if "Function" in line:
            m = FUNCTION.search(line)
            if m:
                if body is not None:
                    yield name, body
                name = m.group(1)
                body = [] if wanted is None or wanted(name) else None
                continue
        if body is None:
            continue
        m = INSTRUCTION.search(line)
        if m:
            guard = (m.group(2) or "").strip()
            opcode = m.group(3)
            if opcode.startswith("CALL"):
                target = m.group(4)
                if calls is not None and not EMULATED_MMA.search(target):
                    target = calls.get(name, {}).get(int(m.group(1), 16), target)
                e = EMULATED_MMA.search(target)
                if e and emulated_kind(e) not in EMULATED_SHAPES:
                    raise ValueError(f"{name}: an emulated MMA {emulated_kind(e)} has no shape")
                if e:
                    opcode = EMULATED_SHAPES[emulated_kind(e)]
            body.append((int(m.group(1), 16), guard not in ("", "@PT"), opcode,
                         m.group(4).strip(), None))
            continue
        m = HIGH_WORD.match(line)
        if m and body and body[-1][4] is None:
            body[-1] = body[-1][:4] + (int(m.group(1), 16),)
    if body is not None:
        yield name, body


def parse_functions(lines, wanted=None, calls=None):
    """{mangled name: body} of every function iter_functions yields."""
    return dict(iter_functions(lines, wanted, calls))


def base_opcode(opcode):
    return opcode.split(".", 1)[0]


def access_bytes(opcode):
    """Bytes one lane moves in a load or store: the width suffix, 4 without one; an LDSM's
    matrices (.1, .2, .4: 4 bytes each)."""
    if opcode.startswith("LDSM"):
        return 16 if ".4" in opcode else 8 if ".2" in opcode else 4
    for suffix, width in WIDTHS:
        if suffix in opcode:
            return width
    return 4


def branch_predicate(operands):
    """The predicate operand of a branch ("!UP0", "UPT", "PT", ...), "" for none."""
    head = operands.split("0x")[0].replace(",", " ").split()
    return head[0] if head and "P" in head[0] else ""


def branch_edges(guarded, opcode, operands):
    """(takes the target, may fall through) of a branch: a guard or a predicate operand makes it
    conditional, PT / UPT unconditional, !PT / !UPT never taken, BRA.DIV divergent. BRA.CONV (a
    runtime-mask shfl / warpsync, #1241) may fall through as well: a converged warp takes it (to
    the inline SHFL of a shuffle, past the emulation of a warpsync); the fall-through is the
    emulation (MOV, the CALL of its callee placed after the last EXIT, a BRA past the inline
    SHFL). longest_iteration counts the taken side."""
    if opcode.startswith(("BRA.DIV", "BRA.CONV")):
        return True, True
    predicate = branch_predicate(operands)
    if predicate in ("!PT", "!UPT"):
        return False, True
    conditional = guarded or (predicate != "" and predicate not in ("PT", "UPT"))
    return True, conditional


def tail_reached(body, last_exit):
    """Whether every instruction after the function's last unconditional EXIT (index `last_exit`)
    is reached from the function's entry. The walk starts at the first instruction and follows
    each instruction's explicit target (a BRA / JMP that can be taken, a CALL) and its
    fall-through (branch_edges); an indirect branch before that EXIT enters every instruction
    after it up to the EXIT (switch_targets' own over-approximation of its cases), one in the tail
    ends the run (successors would give it switch targets), which errs toward unknown flow. A
    jump-table case placed after that EXIT would be entered only by the table, so switch_targets
    would leave it out of the counts silently (#1231); such an instruction makes the flow unknown
    instead. Code the entry never reaches enters nothing: neither a dead block before the EXIT
    that branches into the tail nor a local back edge inside an unentered part of the tail (BRA
    0x500 at 0x510). NOPs and the closing self-branch (BRA to itself, the padding) are exempt."""
    def edge(k):
        """(the explicit target offset or None, may fall through) of instruction k."""
        _, guarded, opcode, operands, *_ = body[k]
        base = base_opcode(opcode)
        target = None
        if base == "CALL" or (base in ("BRA", "JMP") and branch_edges(guarded, opcode, operands)[0]):
            m = TARGET.search(operands)
            target = int(m.group(1), 16) if m else None
        if base in ("BRA", "JMP"):
            falls = branch_edges(guarded, opcode, operands)[1]
        else:
            falls = not (base.startswith(("BRX", "JMX")) or (base in ("EXIT", "RET", "KILL") and not guarded))
        return target, falls

    tail = range(last_exit + 1, len(body))
    index = {body[k][0]: k for k in range(len(body))}
    reached, work = set(), [0] if body else []
    while work:
        k = work.pop()
        if k in reached:
            continue
        reached.add(k)
        target, falls = edge(k)
        if target in index:
            work.append(index[target])
        if falls and k + 1 < len(body):
            work.append(k + 1)
        if k < last_exit and base_opcode(body[k][2]).startswith(("BRX", "JMX")):
            work.extend(range(k + 1, last_exit + 1))
    for k in tail:
        offset, opcode = body[k][0], base_opcode(body[k][2])
        padding = opcode == "NOP" or (opcode == "BRA" and edge(k)[0] == offset)
        if k not in reached and not padding:
            return False
    return True


def switch_targets(body, i):
    """The possible targets of the indirect branch at `i`, a compiled switch (sm_100 / sm_120a
    compile one so, e.g. the routed expert kernels' epilogue): the jump table is in a constant
    bank, so its entries are not read, and the targets are over-approximated by every instruction
    after the branch, up to the reconvergence point R of the BSSY that opens its region where one
    stands within eight instructions before it (BSSY Bn, R), else to the function's last
    unconditional EXIT (its end where no such EXIT follows; None where code after that EXIT is
    entered by no explicit edge, tail_reached, #1231). All
    forward: no edge back, so no loop is made, and a loop the branch sits outside of is counted as
    before. None (unknown flow, the counts left empty) where no instruction follows, or where a
    branch among the targets jumps back (a loop entered from the switch could lose its header's
    dominance and vanish silently)."""
    offset, end = body[i][0], None
    for j in range(i - 1, max(i - 9, -1), -1):
        if base_opcode(body[j][2]) == "BSSY":
            m = TARGET.search(body[j][3])
            if m and int(m.group(1), 16) > offset:
                end = int(m.group(1), 16)
            break
    if end is None:
        # No BSSY: the targets end at the function's last unconditional EXIT. What follows it is
        # entered only by explicit edges (a callee by its CALL; on sm_70 the out-of-line BRA.DIV
        # stubs of the emulated MMA's shuffles, which branch back into the K loop), never by a
        # jump table's case, which lands in the body (#1226: the Situ case made the MoE
        # activation switch a BRX on sm_70).
        exits = [k for k in range(i + 1, len(body))
                 if base_opcode(body[k][2]) == "EXIT" and not body[k][1]]
        if exits:
            end = body[exits[-1]][0]
            if not tail_reached(body, exits[-1]):
                return None
    targets = [k for k in range(i + 1, len(body)) if end is None or body[k][0] <= end]
    for k in targets:
        if base_opcode(body[k][2]) in ("BRA", "JMP"):
            m = TARGET.search(body[k][3])
            # The function's closing self-branch (BRA to itself) is padding, not a loop.
            if m and int(m.group(1), 16) < body[k][0]:
                return None
    return targets or None


def successors(body):
    """The control-flow successors of every instruction (indices into `body`), or None where the
    flow is unknown (an indirect branch outside a BSSY region (switch_targets), a branch to an
    offset outside the function)."""
    at = {offset: i for i, (offset, *_) in enumerate(body)}
    out = []
    for i, (_, guarded, opcode, operands, *_) in enumerate(body):
        nexts = []
        base = base_opcode(opcode)
        if base.startswith(("BRX", "JMX")):
            targets = switch_targets(body, i)
            if targets is None:
                return None
            out.append(targets)
            continue
        if base in ("BRA", "JMP"):
            m = TARGET.search(operands)
            if not m or int(m.group(1), 16) not in at:
                return None
            taken, falls = branch_edges(guarded, opcode, operands)
            if taken:
                nexts.append(at[int(m.group(1), 16)])
            if falls:
                nexts.append(i + 1)
        elif base in ("EXIT", "RET", "KILL") and not guarded:
            pass
        else:
            nexts.append(i + 1)
        out.append([n for n in nexts if n < len(body)])
    return out


def basic_blocks(body, succ):
    """[(first index, last index)] in address order and the edges between them (by block index).
    A leader is the entry, a successor of a branch, or the instruction after a block ender."""
    leaders = {0}
    for i, nexts in enumerate(succ):
        if base_opcode(body[i][2]) in ("BRA", "JMP", "EXIT", "RET", "KILL") or base_opcode(
                body[i][2]).startswith(("BRX", "JMX")):
            leaders.add(i + 1)
            leaders.update(nexts)
    starts = sorted(l for l in leaders if l < len(body))
    block_of = {}
    blocks = []
    for b, s in enumerate(starts):
        e = (starts[b + 1] if b + 1 < len(starts) else len(body)) - 1
        blocks.append((s, e))
        for i in range(s, e + 1):
            block_of[i] = b
    edges = [sorted({block_of[n] for n in succ[e]}) for _, e in blocks]
    return blocks, edges


def reachable(edges, root=0):
    """The blocks the entry reaches."""
    seen, stack = {root}, [root]
    while stack:
        for s in edges[stack.pop()]:
            if s not in seen:
                seen.add(s)
                stack.append(s)
    return seen


def dominators(edges, live):
    """dom[b]: the blocks dominating b (b included) as a bit set, by the iterative data-flow
    form, over the reachable blocks `live` (an unreachable block dominates nothing and keeps the
    full set). Also the predecessor lists, within `live`."""
    n = len(edges)
    preds = [[] for _ in range(n)]
    for b in live:
        for s in edges[b]:
            preds[s].append(b)
    full = (1 << n) - 1
    dom = [full] * n
    dom[0] = 1
    changed = True
    while changed:
        changed = False
        for b in sorted(live):
            if b == 0:
                continue
            new = full
            for p in preds[b]:
                new &= dom[p]
            new |= 1 << b
            if new != dom[b]:
                dom[b] = new
                changed = True
    return dom, preds


def is_back_edge(dom, u, h):
    return bool((dom[u] >> h) & 1)


def natural_loops(edges, dom, preds, live):
    """{header: set of blocks} of every natural loop (back edges to one header merged)."""
    loops = {}
    for u in live:
        for h in edges[u]:
            if not is_back_edge(dom, u, h):
                continue
            members = loops.setdefault(h, {h})
            stack = [u]
            while stack:
                b = stack.pop()
                if b in members:
                    continue
                members.add(b)
                stack.extend(preds[b])
    return loops


def cold_edges(body, blocks):
    """The edges (block, successor) a counted iteration does not take: a BRA.CONV's fall-through,
    the emulation path a converged warp skips (branch_edges). Live all the same: code outside the
    counted loop's blocks counts it among the outside alternatives, as it does BRA.DIV's stubs."""
    starts = {s: b for b, (s, _) in enumerate(blocks)}
    return frozenset((b, starts[e + 1]) for b, (_, e) in enumerate(blocks)
                     if body[e][2].startswith("BRA.CONV") and e + 1 in starts)


def longest_iteration(edges, dom, header, members, weight, cold=frozenset()):
    """The blocks of one iteration of the loop `members` (headed by `header`) on its heaviest
    path: from the header, over the loop's forward edges (the back edges dropped), to a block
    that branches back to the header, maximising the sum of `weight(block)` (a tuple, compared
    lexicographically). The body without its back edges is a DAG for the code nvcc emits; an
    MMA-free loop nested in the body is walked once. `cold`: edges (block, successor) the path
    does not take (a BRA.CONV's fall-through into the emulation a converged warp skips, cold_edges)
    unless it is the block's only forward edge in the loop."""
    forward = {}
    for b in members:
        out = [s for s in edges[b] if s in members and not is_back_edge(dom, b, s)]
        warm = [s for s in out if (b, s) not in cold]
        forward[b] = warm or out
    order, seen, stack = [], {header}, [(header, iter(forward[header]))]
    while stack:  # iterative depth-first walk, post-order
        b, it = stack[-1]
        s = next(it, None)
        if s is None:
            order.append(stack.pop()[0])
        elif s not in seen:
            seen.add(s)
            stack.append((s, iter(forward[s])))
    best, choice = {}, {}
    for b in order:  # post-order: every forward successor is settled before its block
        own = weight(b)
        if header in edges[b]:
            best[b], choice[b] = own, None
        candidates = [(best[s], s) for s in forward[b] if s in best]
        if candidates:
            value, s = max(candidates)
            total = tuple(x + y for x, y in zip(own, value))
            if b not in best or total > best[b]:
                best[b], choice[b] = total, s
    if header not in best:
        return []
    path, b = [], header
    while b is not None:
        path.append(b)
        b = choice[b]
    return path


def mma_shape(opcode):
    """(m, n, k) of an MMA opcode, or None for a shape not in the table."""
    for part in opcode.split(".")[1:]:
        if part in MMA_SHAPES:
            return MMA_SHAPES[part]
    return None


def classify(opcode):
    """The count field of one instruction: mma, a load/store space, shfl, int, fp, uniform, other."""
    base = base_opcode(opcode)
    if base in MMA_OPCODES:
        return "mma"
    if base in LOADS:
        return LOADS[base]
    if base == "SHFL":
        return "shfl"
    if base.startswith("U"):
        return "uniform"
    if base in INT_ALU:
        return "int"
    if base in FP_ALU:
        return "fp"
    return "other"


OPERAND_REGISTER = re.compile(r"^[-~!|]*(U?R(?:Z|\d+))(?:\.\w+)*\|?$")
PREDICATE = re.compile(r"^!?U?P(?:T|\d+)$")
# Instructions that write no general register although a register may lead their operands: whole
# base opcodes (RED is a reduction to memory; REDUX, which writes a uniform register, is not one)
# and the prefixes of the store, branch and barrier families.
NO_REGISTER_WRITE = {"RED", "ISETP", "FSETP", "HSETP2", "DSETP", "LDGSTS", "EXIT", "RET", "CALL",
                     "BSSY", "BSYNC", "WARPSYNC", "DEPBAR", "NOP", "PREEXIT", "ACQBULK", "KILL",
                     "JMP", "PLOP3"}
NO_REGISTER_WRITE_PREFIXES = ("ST", "BRA", "BRX", "JMX", "BAR")
# Ops that write a 64-bit float pair whatever their suffix; F2F / I2F do when their result type
# (the first suffix) is F64.
FP64_WRITERS = {"DADD", "DFMA", "DMUL", "DMNMX"}
# A register operand written plain (no -, ~ or | modifier, no suffix but .reuse): a copy source.
PLAIN_REGISTER = re.compile(r"^U?R\d+(?:\.reuse)?$")


def operand_tokens(operands):
    """The comma-separated operands, each trimmed; a register loses its modifiers and suffixes
    (`R52.reuse`, `-RZ`, `R2.64` become R52, RZ, R2), anything else (an immediate, a constant
    bank, an address) stays as written."""
    out = []
    for f in operands.split(","):
        f = f.strip()
        if not f:
            continue
        m = OPERAND_REGISTER.match(f)
        out.append(m.group(1) if m else f)
    return out


def destination(opcode, tokens):
    """The register an instruction writes (after any predicate it also writes: `SHFL.IDX PT, R4`,
    `LOP3.LUT P0, R6`), or None."""
    base = base_opcode(opcode)
    if base in NO_REGISTER_WRITE or base.startswith(NO_REGISTER_WRITE_PREFIXES):
        return None
    for t in tokens:
        if PREDICATE.match(t):
            continue
        return t if REGISTER.match(t) and t not in ("RZ", "URZ") else None
    return None


def written_registers(opcode, operands):
    """The registers an instruction writes: its destination and the pair, quad or MMA accumulator
    it extends to; none for a store, a branch or a compare."""
    tokens = operand_tokens(operands)
    dest = destination(opcode, tokens)
    if dest is None:
        return set()
    base = base_opcode(opcode)
    raw = operands.split(",")[0]
    if base in MMA_OPCODES:
        width = 2 if ".F16" in opcode and ".F32" not in opcode else 4
    elif base == "LDSM":
        width = 4 if ".4" in opcode else 2 if ".2" in opcode else 1
    elif ".128" in opcode or ".256" in opcode:
        width = 4
    elif ".64" in opcode or ".WIDE" in opcode or ".64" in raw:
        width = 2
    elif base in FP64_WRITERS or (base in ("F2F", "I2F") and opcode.split(".")[1:2] == ["F64"]):
        width = 2
    else:
        width = 1
    m = REGISTER.match(dest)
    return {m.group(1) + str(int(m.group(2)) + k) for k in range(width)}


def ones_definition(guarded, opcode, tokens, operands=""):
    """What an instruction makes of its destination as a 1.0-pair holder: ("const", Rd) for an
    unguarded move of the constant (MOV / UMOV / MOV32I Rd, imm; IMAD.MOV.U32 Rd, RZ, RZ, imm as
    Ampere and Ada spell it; HFMA2 Rd, -RZ, RZ, 1.875, 1.875: the two f16 halves, compared as
    written), ("copy", Rd, Rs) for an unguarded register copy in those forms whose source is
    written plain (`-Rs`, `~Rs` or `|Rs|` make something else of the pair), else None. A guarded
    definition is no definition here: written_registers clears it. `operands` is the raw operand
    text the tokens came from; without it a copy is taken on the tokens alone."""
    if guarded or len(tokens) < 2:
        return None
    base = base_opcode(opcode)
    move = base in ("MOV", "MOV32I", "UMOV") or opcode.startswith("IMAD.MOV")
    if move and all(t == "RZ" for t in tokens[1:-1]):
        if tokens[-1] in ONES:
            return ("const", tokens[0])
        source = operands.split(",")[-1].strip() if operands else tokens[-1]
        if PLAIN_REGISTER.match(source) and REGISTER.match(tokens[-1]):
            return ("copy", tokens[0], tokens[-1])
    if base == "HFMA2" and len(tokens) == 5 and tokens[1:3] == ["RZ", "RZ"] and \
            tuple(tokens[3:5]) in ONES_HALVES:
        return ("const", tokens[0])
    return None


TOP, IS_ONES, NOT_ONES = 0, 1, 2


def meet(a, b):
    if a == TOP:
        return b
    if b == TOP or a == b:
        return a
    return NOT_ONES


def ones_mma_indices(body, succ):
    """Indices of the MMAs whose A operand holds the 1.0 pair on every path that reaches them: a
    reaching-definitions pass over the control flow (`succ`, successors()) for the registers a
    ones constant is ever moved into, and their copies. A register is ONES after an unguarded
    constant move or a copy of a ONES register, NOT after any other write (a guarded one too) and
    at the entry, and the meet of two paths is ONES only where both are; a redefinition later in
    the loop body reaches the loop's top through the back edge."""
    tokens = [operand_tokens(operands) for _, _, _, operands, *_ in body]
    defs = [ones_definition(g, op, t, operands)
            for (_, g, op, operands, *_), t in zip(body, tokens)]
    tracked = {d[1] for d in defs if d and d[0] == "const"}
    grown = True
    while grown:  # the copies of tracked registers, transitively
        grown = False
        for d in defs:
            if d and d[0] == "copy" and d[2] in tracked and d[1] not in tracked:
                tracked.add(d[1])
                grown = True
    if not tracked:
        return set()
    preds = [[] for _ in body]
    for i, nexts in enumerate(succ):
        for n in nexts:
            preds[n].append(i)
    written = [written_registers(op, operands) & tracked for _, _, op, operands, *_ in body]
    order = sorted(tracked)
    index = {r: k for k, r in enumerate(order)}
    state_in = [[TOP] * len(order) for _ in body]
    state_out = [[TOP] * len(order) for _ in body]
    changed = True
    while changed:
        changed = False
        for i in range(len(body)):
            inc = [NOT_ONES] * len(order) if i == 0 else [TOP] * len(order)
            for p in preds[i]:
                inc = [meet(a, b) for a, b in zip(inc, state_out[p])]
            out = list(inc)
            for r in written[i]:
                out[index[r]] = NOT_ONES
            d = defs[i]
            if d and d[1] in tracked:
                if d[0] == "const":
                    out[index[d[1]]] = IS_ONES
                elif d[2] in tracked:
                    out[index[d[1]]] = inc[index[d[2]]]
            if inc != state_in[i] or out != state_out[i]:
                state_in[i], state_out[i] = inc, out
                changed = True
    found = set()
    for i, (_, _, opcode, *_) in enumerate(body):
        if base_opcode(opcode) in MMA_OPCODES and len(tokens[i]) >= 2:
            a = tokens[i][1]
            if a in tracked and state_in[i][index[a]] == IS_ONES:
                found.add(i)
    return found


class LoopCounts:
    """The K loop's counts of one kernel (the module docstring). `loops` is the number of
    candidate loops (0: none found, the counts are then 0); `mma_shape` the MMA opcode, `-`
    without one, `a:n+b:m` where shapes mix. `scheduled`: the static-schedule fields
    (SCHEDULE_FIELDS) are known, from the control codes of every instruction; a schema 2 row and
    a text without control codes leave them out. `pipes`: the row carries the pipe counts
    and the wait classes (SECTION_FIELDS) after the schedule; they are counted either way,
    written only where set."""

    def __init__(self):
        self.loops = 0
        self.k_iter = 0
        self.mma_shape = "-"
        for f in (COUNT_FIELDS + SCHEDULE_FIELDS + PIPE_FIELDS + WAIT_FIELDS + INFLIGHT_FIELDS +
                  STREAM_FIELDS + PROLOGUE_FIELDS + PRODUCER_FIELDS):
            setattr(self, f, 0)
        self.scheduled = False
        self.pipes = False
        self.waits = False
        self.inflight = False
        self.streamed = False
        self.chained = False
        self.prologue = False
        self.producer = False

    def columns(self):
        if not self.scheduled:
            return LOOP_COLUMNS
        if not self.pipes:
            return COLUMNS + (() if not self.streamed else
                              STREAM_FIELDS if self.chained else STREAM_FIELDS_5)
        # The order of kernel_facts.py Family.schema_columns, from_row and the C++ header check
        # (kernel_facts.cpp); no family carries both the producer loop and the loads in flight.
        return (COLUMNS + PIPE_FIELDS + (WAIT_FIELDS if self.waits else ()) +
                (PRODUCER_FIELDS if self.producer else ()) +
                (INFLIGHT_FIELDS if self.inflight else ()) +
                (PROLOGUE_FIELDS if self.prologue else ()))

    def row(self):
        """The snapshot's columns (COLUMNS, LOOP_COLUMNS without the schedule, COLUMNS and
        SECTION_FIELDS with the pipes), as strings."""
        return [str(getattr(self, c)) for c in self.columns()]

    def without_schedule(self):
        """A copy without the schedule fields, as a schema 2 row reads."""
        c = LoopCounts()
        for name in LOOP_COLUMNS:
            setattr(c, name, getattr(self, name))
        return c

    def with_pipes(self, pipes=True, prologue=False, waits=False, producer=False, inflight=False):
        """This row's columns with (or without) the pipe counts, and after them the wait classes
        (WAIT_FIELDS, the mmq, w4a8 and vec sections) and then the producer loop's
        (PRODUCER_FIELDS, the w4a8 section) or the loads in flight (INFLIGHT_FIELDS, the vec
        section), or the prologue loop's (PROLOGUE_FIELDS, the r8 section), each only with the
        pipes, the counts unchanged."""
        assert not (waits and prologue)
        assert not producer or waits
        assert not inflight or (waits and not producer)
        self.pipes = pipes
        self.waits = waits and pipes
        self.producer = producer and self.waits
        self.inflight = inflight and self.waits
        self.prologue = prologue and pipes
        return self

    def with_streamed(self, streamed=True):
        """This row's columns with (or without) the weight loads in flight after the schedule
        (STREAM_FIELDS, the register-MMA rows; no pipe counts with them), the counts unchanged."""
        assert not (streamed and self.pipes)
        self.streamed = self.chained = streamed
        return self

    @classmethod
    def from_row(cls, fields):
        """The counts of a snapshot row's loop columns, with the schedule (COLUMNS), without it
        (LOOP_COLUMNS) or with the schedule and the pipes (COLUMNS + SECTION_FIELDS); ValueError on
        a field that is no count."""
        piped = len(COLUMNS) + len(PIPE_FIELDS)
        widths = (len(COLUMNS), len(LOOP_COLUMNS), piped, piped + len(WAIT_FIELDS),
                  piped + len(WAIT_FIELDS) + len(PRODUCER_FIELDS),
                  piped + len(WAIT_FIELDS) + len(INFLIGHT_FIELDS), piped + len(PROLOGUE_FIELDS),
                  len(COLUMNS) + len(STREAM_FIELDS), len(COLUMNS) + len(STREAM_FIELDS_5))
        assert len(set(widths)) == len(widths)
        if len(fields) not in widths:
            raise ValueError(f"{len(fields)} loop fields, {' or '.join(map(str, widths))} columns")
        c = cls()
        c.scheduled = len(fields) != len(LOOP_COLUMNS)
        if len(fields) in (len(COLUMNS) + len(STREAM_FIELDS), len(COLUMNS) + len(STREAM_FIELDS_5)):
            c.streamed = True
            c.chained = len(fields) == len(COLUMNS) + len(STREAM_FIELDS)
            for name, value in zip(COLUMNS + STREAM_FIELDS, fields):
                setattr(c, name, value if name == "mma_shape" else int(value))
            return c
        c.pipes = len(fields) >= piped
        c.producer = len(fields) == piped + len(WAIT_FIELDS) + len(PRODUCER_FIELDS)
        c.inflight = len(fields) == piped + len(WAIT_FIELDS) + len(INFLIGHT_FIELDS)
        c.waits = len(fields) == piped + len(WAIT_FIELDS) or c.producer or c.inflight
        c.prologue = len(fields) == piped + len(PROLOGUE_FIELDS)
        extra = (WAIT_FIELDS + (PRODUCER_FIELDS if c.producer else ()) +
                 (INFLIGHT_FIELDS if c.inflight else ()) if c.waits else PROLOGUE_FIELDS)
        for name, value in zip(COLUMNS + PIPE_FIELDS + extra, fields):
            setattr(c, name, value if name == "mma_shape" else int(value))
        return c

    def schedule_problems(self):
        """What the schedule fields cannot be, as text (empty where they hold): every issued
        instruction waits at least one clock (ptxas writes a stall of 0 only on code no path
        reaches: the padding NOPs, the trailing self-branch), so a stall sum is at least its
        instruction count; the waits, the local waits and the barriers are instructions of their
        part."""
        if not self.scheduled:
            return []
        out = []
        if self.stall_sum < self.total:
            out.append(f"stall_sum {self.stall_sum} < total {self.total}")
        if not 0 <= self.sb_waits_local <= self.sb_waits <= self.total:
            out.append(f"sb_waits_local {self.sb_waits_local}, sb_waits {self.sb_waits}, "
                       f"total {self.total} out of order")
        if self.outside_stall < self.outside_total:
            out.append(f"outside_stall {self.outside_stall} < outside_total {self.outside_total}")
        if not (0 <= self.outside_waits <= self.outside_total and
                0 <= self.outside_bar <= self.outside_total):
            out.append(f"outside_waits {self.outside_waits} or outside_bar {self.outside_bar} "
                       f"above outside_total {self.outside_total}")
        return out

    def __eq__(self, other):
        return isinstance(other, LoopCounts) and self.row() == other.row()

    def __repr__(self):
        pairs = zip(self.columns(), self.row())
        return "LoopCounts(" + " ".join(f"{c}={v}" for c, v in pairs) + ")"


def controls(body):
    """The Control of every instruction of a body, or None where one has no high word."""
    if any(len(ins) < 5 or ins[4] is None for ins in body):
        return None
    return [Control(ins[4]) for ins in body]


def schedule_counts(body, control, iteration, outside):
    """{field: value} of SCHEDULE_FIELDS (module docstring): `iteration`, the indices of the
    counted iteration in the order it executes, `outside`, the indices of the code outside the K
    loop. The local waits follow the scoreboards along the iteration walked twice, the second
    walk counted: a wait clears the scoreboards of its mask, a write barrier set by an LDL makes
    its scoreboard local until then."""
    out = dict.fromkeys(SCHEDULE_FIELDS + WAIT_FIELDS, 0)
    out["ldg_peak"], out["ldg_peak_bytes"] = peak_loads_in_flight(
        body, control, iteration, 2, lambda opcode: base_opcode(opcode) in GLOBAL_LOADS)
    streamed = lambda opcode: base_opcode(opcode) in GLOBAL_LOADS and ".EF" in opcode
    out["wldg_peak"], out["wldg_peak_bytes"] = peak_loads_in_flight(
        body, control, iteration, 2, streamed)
    # The waits on any global load: the ggml decoders read their weights with a plain LDG (no
    # .EF), and an activation load issued with a trip's weights returns in the same generation,
    # so the generation's one wait exposes the weights' DRAM latency either way.
    out["wglb_waits"], out["wglb_gap"] = weight_wait_gaps(
        body, control, iteration, 2, lambda opcode: base_opcode(opcode) in GLOBAL_LOADS)
    out["wldg_chain"] = weight_chain(body, control, iteration)
    for i in iteration:
        out["stall_sum"] += control[i].stall
        out["sb_waits"] += control[i].wait_mask != 0
    local = [False] * 6
    glob = [False] * 6
    shared = [False] * 6
    for walk in (0, 1):
        for i in iteration:
            c = control[i]
            if c.wait_mask:
                waited = [b for b in range(6) if (c.wait_mask >> b) & 1]
                if walk and any(local[b] for b in waited):
                    out["sb_waits_local"] += 1
                if walk and any(glob[b] for b in waited):
                    out["sb_waits_global"] += 1
                elif walk and any(shared[b] for b in waited):
                    out["sb_waits_shared"] += 1
                for b in waited:
                    local[b] = glob[b] = shared[b] = False
            if c.write_barrier != NO_BARRIER:
                op = base_opcode(body[i][2])
                if op == "LDL":
                    local[c.write_barrier] = True
                elif op in GLOBAL_LOADS:
                    glob[c.write_barrier] = True
                elif op in ("LDS", "LDSM"):
                    shared[c.write_barrier] = True
    outside_counts(body, control, outside, out)
    out["glb_waits"] = global_waits(body, control, iteration, 2)
    out["outside_glb_waits"] = global_waits(body, control, outside, 1)
    return out


def global_waits(body, control, indices, walks):
    """The waits of `indices` (in order, walked `walks` times, the last one counted) that expose a
    global load's latency, one per generation of loads: a wait counts where a scoreboard of its
    mask holds a global load (GLOBAL_LOADS) issued after the last counted wait. Loads issued in
    one burst return together, so the waits on the rest of the burst expose nothing more. The
    static stalls between a load and its wait are not taken off (the law adds both)."""
    pending = [None] * 6  # per scoreboard: the generation of its newest pending global load
    generation, count = 0, 0
    for walk in range(walks):
        for i in indices:
            c = control[i]
            if c.wait_mask:
                waited = [b for b in range(6) if (c.wait_mask >> b) & 1]
                if any(pending[b] == generation for b in waited):
                    if walk == walks - 1:
                        count += 1
                    generation += 1
                for b in waited:
                    pending[b] = None
            if c.write_barrier != NO_BARRIER and base_opcode(body[i][2]) in GLOBAL_LOADS:
                pending[c.write_barrier] = generation
    return count


def weight_wait_gaps(body, control, indices, walks, is_load):
    """(waits, gap): over `indices` walked `walks` times, the last walk counted, the waits that
    expose a load `is_load` accepts, one per generation (global_waits' rule: a wait counts where
    a scoreboard of its mask holds such a load issued since the last counted wait), and the static
    stall clocks from each counted generation's first load to its wait, summed. A load issued in
    the walk before (a ring's next-trip load) is counted from its issue there, so a schedule that
    loads a trip ahead covers about an iteration of the latency."""
    pending = [None] * 6  # per scoreboard: (generation, clock of its oldest pending load)
    generation, waits, gap, clock = 0, 0, 0, 0
    for walk in range(walks):
        for i in indices:
            c = control[i]
            if c.wait_mask:
                waited = [b for b in range(6) if (c.wait_mask >> b) & 1]
                hit = [pending[b][1] for b in waited
                       if pending[b] is not None and pending[b][0] == generation]
                if hit:
                    if walk == walks - 1:
                        waits += 1
                        gap += clock - min(hit)
                    generation += 1
                for b in waited:
                    pending[b] = None
            if c.write_barrier != NO_BARRIER and is_load(body[i][2]):
                b = c.write_barrier
                if pending[b] is None or pending[b][0] != generation:
                    pending[b] = (generation, clock)
            clock += c.stall
    return waits, gap


# weight_chain's clocks: a load's from the DRAM (about 250 ns of a board at rest), one's that the L1
# holds, and any other instruction's a scoreboard waits for.
CHAIN_DRAM_CLOCKS, CHAIN_L1_CLOCKS, CHAIN_OTHER_CLOCKS = 640, 36, 20
CHAIN_LINE_BYTES = 128
LOAD_ADDRESS = re.compile(r"\[R(\d+)[^\]+]*(?:\+(0x[0-9a-f]+))?")


def activation_loads(body, indices):
    """The global loads of `indices` whose registers go into an MMA as they are: the activations.
    (A decoder works on what it loads of the weight before it multiplies.)"""
    found, twice = set(), indices + indices
    for at, i in enumerate(indices):
        if base_opcode(body[i][2]) not in GLOBAL_LOADS:
            continue
        loaded = written_registers(body[i][2], body[i][3])
        for j in twice[at + 1:at + 1 + len(indices)]:
            opcode, operands = body[j][2], body[j][3].split(",")
            read = [int(n) for f in operands[1:] for n, _ in SASS_READ_REGISTER.findall(f)]
            if base_opcode(opcode) in MMA_OPCODES:
                if loaded & {f"R{n + k}" for n in read for k in (0, 1)}:
                    found.add(i)
                    break
            elif loaded & {f"R{n}" for n in read}:
                break
            if loaded & written_registers(opcode, body[j][3]):
                break
    return found


def weight_chain(body, control, indices, walks=10):
    """The DRAM latencies that a warp alone on its SM waits for one after another in the iteration
    `indices`, in hundredths: the clocks of a trip, with every instruction issued when the
    scoreboards of its mask are back, past the stall clocks, over CHAIN_DRAM_CLOCKS. The iteration
    is walked `walks` times and the last ones counted.

    A load comes from the DRAM where it is the first of the weight at its line: the first at an
    address register since that was written, for each 128 bytes of its offsets. The others of the
    line come with it, and from the L1 later; so do the activations (activation_loads), which the
    SM's other CTAs read too. An upper bound: a register written anew counts as a new line, though
    a plane of few bytes stays in one for several trips.

    Against lone warps on nine boards, the means over 17 to 18 ggml formats, w4x1: sm_75 5.3 for
    4.8 measured, sm_86 2.9 for 2.7, sm_89 2.9 for 3.0, sm_120a 3.6 for 2.4; a format alone is off
    by about one (DECISIONS 317)."""
    if not indices:
        return 0
    cached = activation_loads(body, indices)
    ready, lines, clock, marks = [0] * 6, {}, 0, []
    for _ in range(walks):
        for i in indices:
            c, opcode, operands = control[i], body[i][2], body[i][3]
            clock = max([clock] + [ready[b] for b in range(6) if (c.wait_mask >> b) & 1])
            back = clock + CHAIN_OTHER_CLOCKS
            written = written_registers(opcode, operands)
            if base_opcode(opcode) in GLOBAL_LOADS:
                back = clock + CHAIN_L1_CLOCKS
                m = LOAD_ADDRESS.search(operands)
                if i not in cached and m:
                    line = (f"R{m.group(1)}", int(m.group(2) or "0", 16) // CHAIN_LINE_BYTES)
                    back = max(back, lines.setdefault(line, clock + CHAIN_DRAM_CLOCKS))
            for line in [x for x in lines if x[0] in written]:
                del lines[line]
            if c.write_barrier != NO_BARRIER:
                ready[c.write_barrier] = max(ready[c.write_barrier], back)
            if c.read_barrier != NO_BARRIER:
                ready[c.read_barrier] = max(ready[c.read_barrier], clock + CHAIN_OTHER_CLOCKS)
            clock += c.stall
        marks.append(clock)
    trip = (marks[-1] - marks[2]) / (walks - 3)
    stalls = sum(control[i].stall for i in indices)
    return max(0, round(100 * (trip - stalls) / CHAIN_DRAM_CLOCKS))


SASS_READ_REGISTER = re.compile(r"\bR(\d+)(\.64)?\b")
DEPBAR_LE = re.compile(r"SB(\d)\s*,\s*(0x[0-9a-f]+|\d+)")


def peak_loads_in_flight(body, control, indices, walks, is_load):
    """(loads, bytes): the most loads `is_load(opcode)` accepts that the SASS keeps in flight a
    lane, and the most bytes a lane they hold, over `indices` (in the order they execute) walked
    `walks` times, the last walk counted: a loop's loads issued late in one trip and waited on in
    the next count together. A load stays in flight until something waits for it:
    - an instruction reads or overwrites a register it writes;
    - an instruction's wait mask names the scoreboard the load set (every load on that scoreboard
      is then back);
    - a `DEPBAR.LE SBx, n` leaves at most n loads outstanding on SBx (the oldest are back).
    `control` None (a body without control words) is read by its registers alone. A count of what
    the text lets be in flight, not a schedule: no branch is followed. warp_inflight's
    peak_in_flight (the 16-byte loads of its probe) is this rule."""
    pending, peak, peak_bytes = [], 0, 0  # [(registers, scoreboard, bytes)], in issue order
    for walk in range(walks):
        for i in indices:
            opcode, operands = body[i][2], body[i][3]
            c = control[i] if control is not None else None
            if c is not None and c.wait_mask:
                pending = [p for p in pending
                           if p[1] == NO_BARRIER or not c.wait_mask >> p[1] & 1]
            if base_opcode(opcode) == "DEPBAR":
                m = DEPBAR_LE.search(operands)
                if m:
                    sb, keep = int(m.group(1)), int(m.group(2), 0)
                    mine = [k for k, p in enumerate(pending) if p[1] == sb]
                    done = set(mine[:max(0, len(mine) - keep)])
                    pending = [p for k, p in enumerate(pending) if k not in done]
            written = written_registers(opcode, operands)
            fields = operands.split(",")
            reads = set()
            # The registers read: every one named after the destination (its first operand, where
            # the instruction writes one), a .64 address as its pair.
            for f in fields[1:] if written else fields:
                for m in SASS_READ_REGISTER.finditer(f):
                    n = int(m.group(1))
                    reads.update({f"R{n}", f"R{n + 1}"} if m.group(2) else {f"R{n}"})
            pending = [p for p in pending if not (p[0] & reads or p[0] & written)]
            if is_load(opcode):
                pending.append((written, c.write_barrier if c is not None else NO_BARRIER,
                                access_bytes(opcode)))
                if walk == walks - 1:
                    peak = max(peak, len(pending))
                    peak_bytes = max(peak_bytes, sum(p[2] for p in pending))
    return peak, peak_bytes


def outside_counts(body, control, outside, out):
    """Adds the outside fields of SCHEDULE_FIELDS over `outside` to `out`."""
    for i in outside:
        out["outside_total"] += 1
        out["outside_stall"] += control[i].stall
        out["outside_waits"] += control[i].wait_mask != 0
        out["outside_bar"] += base_opcode(body[i][2]) == "BAR"
    return out


def loop_counts(body, tiles=1, marker=None, prologue_marker=None, producer=None):
    """loop_counts_of (below), and where `prologue_marker` names an opcode (F2I), the counts of
    the loop that opcode marks in the same body as the PROLOGUE_FIELDS (the R8 kernels'
    activation quantizer). A row writes them only under with_pipes(prologue=True). Where
    `producer` is (marker, excluded) (BAR, every MMA opcode and the dp4a), the counts of the loop
    the marker marks that holds no excluded opcode as the PRODUCER_FIELDS (the w4a8 producer warps' loop), written
    under with_pipes(producer=True)."""
    out = loop_counts_of(body, tiles, marker)
    if producer is not None:
        prod = loop_counts_of(body, 1, producer[0], exclude=producer[1])
        for field, source in PRODUCER_OF.items():
            setattr(out, field, getattr(prod, source))
    if prologue_marker is not None:
        # The quantizer's loop holds no dp4a: a codec whose weight decode converts with F2I
        # (NVFP4's) has F2I in the dp4a loop too, which is not the prologue.
        pro = loop_counts_of(body, 1, prologue_marker, exclude=marker)
        for field, source in PROLOGUE_OF.items():
            setattr(out, field, getattr(pro, source))
    return out


def loop_counts_of(body, tiles=1, marker=None, exclude=None):
    """The K loop's LoopCounts of a function body (iter_functions); `tiles` the m16n8 tiles one
    warp accumulates (m_tiles * n_tiles * row sets), for k_iter. The schedule fields where every
    instruction carries its control code. `marker`, an opcode (IDP), marks the loop of a kernel
    without tensor-core MMAs (the R8 decode kernels' dp4a); otherwise the MMAs mark it, or FFMA
    where the body has none (Volta's emulated MMA)."""
    out = LoopCounts()
    if not body:
        return out
    control = controls(body)

    def scheduled(iteration, outside):
        if control is not None:
            for name, value in schedule_counts(body, control, iteration, outside).items():
                setattr(out, name, value)
            out.scheduled = True
        return out

    succ = successors(body)
    if succ is None:  # unknown flow: no loop and nothing counted, the schedule's parts too
        return scheduled([], [])
    blocks, edges = basic_blocks(body, succ)
    live = reachable(edges)
    dom, preds = dominators(edges, live)
    loops = natural_loops(edges, dom, preds, live)
    has_mma = any(base_opcode(op) in MMA_OPCODES for _, _, op, *_ in body)
    marked_opcodes = (marker,) if marker is not None else MMA_OPCODES if has_mma else ("FFMA",)

    def marker(op):
        return base_opcode(op) in marked_opcodes

    def indices(members):
        for b in sorted(members):
            s, e = blocks[b]
            yield from range(s, e + 1)

    def in_order(path):
        for b in path:
            s, e = blocks[b]
            yield from range(s, e + 1)

    def weight(b):
        s, e = blocks[b]
        return (sum(1 for i in range(s, e + 1) if marker(body[i][2])), e - s + 1)

    marked = {h: sum(weight(b)[0] for b in m) for h, m in loops.items()}
    candidates = [h for h, n in marked.items() if n > 0]
    if exclude is not None:  # a loop holding an excluded opcode (one, or a tuple) is no candidate
        excluded = (exclude,) if isinstance(exclude, str) else tuple(exclude)
        candidates = [h for h in candidates
                      if not any(base_opcode(body[i][2]) in excluded for i in indices(loops[h]))]
    innermost = [h for h in candidates
                 if not any(o != h and loops[o] < loops[h] for o in candidates)]
    cold = cold_edges(body, blocks)
    iterations = {h: longest_iteration(edges, dom, h, loops[h], weight, cold) for h in innermost}
    iterations = {h: p for h, p in iterations.items() if p}
    out.loops = len(iterations)
    if not iterations:
        return scheduled([], list(indices(live)))
    path = max(iterations.values(),
               key=lambda p: tuple(sum(w) for w in zip(*(weight(b) for b in p))))
    ones = ones_mma_indices(body, succ) if has_mma else set()
    shapes = Counter()
    mnk_sum = 0
    unknown_shape = False
    for i in indices(path):
        opcode = body[i][2]
        kind = classify(opcode)
        out.total += 1
        pipe = PIPE_OF.get(base_opcode(opcode))
        if pipe:
            setattr(out, pipe, getattr(out, pipe) + 1)
        if kind == "mma":
            out.mma += 1
            shapes[opcode] += 1
            if i in ones:
                out.mma_ones += 1
            else:
                shape = mma_shape(opcode)
                if shape:
                    mnk_sum += shape[0] * shape[1] * shape[2]
                else:
                    unknown_shape = True
        elif kind in ("ldg", "ld", "ldgsts", "lds", "sts", "local"):
            setattr(out, kind, getattr(out, kind) + 1)
            setattr(out, kind + "_bytes", getattr(out, kind + "_bytes") + 32 * access_bytes(opcode))
        else:
            setattr(out, kind, getattr(out, kind) + 1)
    if shapes:
        if len(shapes) == 1:
            out.mma_shape = next(iter(shapes))
        else:
            out.mma_shape = "+".join(f"{s}:{n}" for s, n in sorted(shapes.items()))
        per_tile = 16 * 8 * tiles
        if mnk_sum and not unknown_shape and mnk_sum % per_tile == 0:
            out.k_iter = mnk_sum // per_tile
    elif marked_opcodes == ("IDP",):
        # A dp4a loop (the R8 kernels): each IDP is 4 int8 products of one lane, so a warp's 32
        # lanes cover 128 K values per IDP and (row, token) product; `tiles` is the products one
        # warp accumulates (rows x row sets x token slots).
        idp = sum(1 for i in indices(path) if base_opcode(body[i][2]) == "IDP")
        if idp and (128 * idp) % tiles == 0:
            out.k_iter = 128 * idp // tiles
    # Outside: what the entry reaches beyond the blocks of the loop whose iteration was counted
    # (its header is the path's first block).
    return scheduled(list(in_order(path)), list(indices(live - loops[path[0]])))
