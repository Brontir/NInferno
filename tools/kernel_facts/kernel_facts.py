#!/usr/bin/env python3
"""The kernel-facts snapshot of one build architecture (#612, #613): what ptxas made of the
generic path's register-MMA kernels, read off the linked binary with `cuobjdump
--dump-resource-usage` (registers, stack, local and shared memory) and `cuobjdump -sass` (the
instructions of the K loop, counted per iteration: sass_counts.py), and written as committed data
(src/ops/generic/data/kernel_facts/sm_<arch>.txt). No GPU is involved: the selector's price reads
these files (ops/generic/kernel_facts.h), never the host GPU's kernels, so a decision is the same
on every machine, whatever nvcc or driver.

    kernel_facts.py extract --binary BIN --arch 89 --nvcc 13.4.92 [--flags TEXT]
                            [--source-root DIR] [-o FILE]
    kernel_facts.py check   --binary BIN --expected FILE [--nvcc VER] [--stamp FILE]
    kernel_facts.py hash    --source-root DIR

`extract` writes the snapshot (stdout without -o). `check` extracts the same from BIN and compares
it with FILE row by row: exit 0 where they agree, 1 where they differ (every differing kernel is
named, with the line to regenerate), 77 where BIN was compiled by another nvcc than FILE records
(or one of its sections records) and holds the same kernels (ptxas then allocates other registers
and schedules other instructions by construction; the price still reads FILE, so the decisions stay
the release's), 3 on a usage or tool error. A kernel added or removed fails under any nvcc. 77 is
not a pass: the resources were not compared, and the last line says so in a form a gate greps
(NOT_CHECKED_MARK, #1509: `KERNEL FACTS NOT CHECKED: build nvcc X, snapshot nvcc Y (sm_NN):
resources not compared`; tools/audit/ctest_skips.sh lists it after a ctest run).

The binary is the linked executable or shared library (any program that links ninferno_ops):
under relocatable device code the per-unit objects report no shared memory and a smaller stack
for a kernel, the device link decides them. `cuobjdump` and `cu++filt` come from the CUDA
toolkit's bin directory (--cuda-bin, else the directory of `nvcc` on PATH, else CUDA_PATH). The
SASS pass disassembles the register-MMA kernels in batches (--sass-batch; 1.5 GB of memory
each, several at once: sass_jobs, NINFERNO_SASS_JOBS) and keeps only their loops; --sass-dump reads a saved
`cuobjdump -sass` instead, --no-sass leaves the loop columns out (a resources-only check).

A kernel's key: the decoder type, the schedule's template arguments (warps_m, warps_k, m_tiles,
n_tiles, cluster: the entries of NINFERNO_GENERIC_RMMA_SCHEDULES, generic_schedules.h), the
epilogue, the latency variant and where the min-term sums come from (`sums`: rmma_kernel's
RmmaSums, 0 the MMA with ones, 1 FP32 adds, 2 the pre-summed plane; a binary from before it
spells the adds as a bool, read as 0 / 1), as they stand in the demangled symbol; the
engine builds the same key from the template arguments it launches (generic_gemm_launch.cuh),
so nothing is retyped. Names are written in the canonical form of both sides: the namespace
`ninferno::ops::detail::generic::` dropped, no spaces, integer template arguments bare and bools
as true/false.

After the register-MMA rows a snapshot holds one section per further kernel family (FAMILIES,
#785): ggml's matrix kernel `mul_mat_q<type, J, fallback, prec>` (mmq) and the W4A8 tiles
(w4a8), each with its own nvcc, kernel count and columns (`family_nvcc`, `family_kernels`,
`family_columns` after its `family <name>` line), and the pipe counts of the loop
(sass_counts.PIPE_FIELDS) besides schema 4's, then the wait classes (sass_counts.WAIT_FIELDS,
mmq and w4a8) and in w4a8 the producer warps' loop (sass_counts.PRODUCER_FIELDS); the R8 decode kernels (r8, #613 PR-10) the same way, their loop marked by the
dp4a and the quantizer's loop after the pipe counts. `extract --families mmq,w4a8 --update FILE`
rewrites those sections alone and keeps the rest of FILE byte for byte. `check` compares every
section the snapshot has: in full where the build's nvcc is the one the section records, its
kernel set alone otherwise (then 77 with the NOT CHECKED line naming the sections, unless anything
differs); a family the snapshot has no section for is named and not checked.
"""

import argparse
import collections
import concurrent.futures
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass_counts  # noqa: E402

SCHEMA = 5
NAMESPACE = "ninferno::ops::detail::generic::"
FAMILY = "rmma"
RESOURCE_COLUMNS = ("registers", "stack", "local", "shared")
KEY_COLUMNS = ("decoder", "warps_m", "warps_k", "m_tiles", "n_tiles", "cluster", "epilogue",
               "latency", "sums")
ROW_HEAD = ("family",) + KEY_COLUMNS + RESOURCE_COLUMNS
COLUMNS = " ".join(ROW_HEAD + sass_counts.COLUMNS + sass_counts.STREAM_FIELDS)
# The columns line of every snapshot `check` reads, and the loop fields its rows carry: schema 1
# the resources alone (`extract --no-sass`), 4 the counts and the static schedule, 5 those and the
# weight loads in flight (sass_counts.STREAM_FIELDS, #1196). Schema 4 is read (an --update of
# another family keeps its rows) and written only where its rows are; older formats (the counts
# without a schedule, the critical-path columns) are not read: regenerate the file.
SCHEMA_COLUMNS = {
    1: (ROW_HEAD, 0),
    4: (ROW_HEAD + sass_counts.COLUMNS, len(sass_counts.COLUMNS)),
    5: (ROW_HEAD + sass_counts.COLUMNS + sass_counts.STREAM_FIELDS,
        len(sass_counts.COLUMNS) + len(sass_counts.STREAM_FIELDS)),
}
EPILOGUE_SWIGLU = 2  # Epilogue::SwiGlu (generic_gemm.h): two row sets per warp
# The sources whose text decides the device code: the CUDA units and headers of the ops tree.
SOURCE_GLOBS = (".cu", ".cuh")
SOURCE_DIRS = ("src/ops",)


def fail(message, code=3):
    print(f"kernel_facts: {message}", file=sys.stderr)
    sys.exit(code)


def cuda_tool(name, cuda_bin):
    """cuobjdump / cu++filt: from --cuda-bin, beside nvcc on PATH, or under CUDA_PATH."""
    candidates = []
    if cuda_bin:
        candidates.append(os.path.join(cuda_bin, name))
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.append(os.path.join(os.path.dirname(os.path.realpath(nvcc)), name))
    for var in ("CUDA_PATH", "CUDA_HOME"):
        if os.environ.get(var):
            candidates.append(os.path.join(os.environ[var], "bin", name))
    candidates.append(name)
    for c in candidates:
        found = shutil.which(c) or shutil.which(c + ".exe")
        if found:
            return found
    fail(f"{name} not found (pass --cuda-bin <cuda>/bin)")


RESERVED_SHARED_PER_CTA = 1024


def sm_major(arch):
    """The major compute capability of "sm_90", "sm_120a", "sm_86"."""
    digits = re.match(r"sm_(\d+)", arch).group(1)
    return int(digits[:-1])


def resource_usage(binary, cuda_bin, dump=None):
    """[(arch, mangled name, (REG, STACK, LOCAL, SHARED))] over every fatbin image of the binary
    (or of a saved `cuobjdump --dump-resource-usage` output, `dump`)."""
    if dump:
        with open(dump) as f:
            text = f.read()
    else:
        out = subprocess.run([cuda_tool("cuobjdump", cuda_bin), "--dump-resource-usage", binary],
                             capture_output=True, text=True)
        if out.returncode != 0:
            fail(f"cuobjdump failed on {binary}: {out.stderr.strip()[:400]}")
        text = out.stdout
    facts = []
    arch = None
    function = None
    for line in text.splitlines():
        m = re.match(r"\s*arch = (sm_\w+)", line)
        if m:
            arch = m.group(1)
            continue
        m = re.match(r"\s*Function (\S+):", line)
        if m:
            function = m.group(1)
            continue
        m = re.match(r"\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", line)
        if m and function is not None:
            reg, stack, shared, local = (int(v) for v in m.groups())
            # From sm_90 on, cuobjdump's SHARED counts the 1 KiB the driver reserves per CTA
            # (sm_90: on every kernel; sm_100 and sm_120: on a kernel with static shared memory).
            # The runtime's static size (cudaFuncAttributes::sharedSizeBytes) leaves it out, and the
            # occupancy rule adds it itself (reserved_shared_bytes_per_cta), so the snapshot keeps
            # the runtime's figure. Checked on sm_120a: 714 of 1152 launched kernels, each +1024.
            if arch is not None and sm_major(arch) >= 9:
                shared = max(0, shared - RESERVED_SHARED_PER_CTA)
            facts.append((arch, function, (reg, stack, local, shared)))
            function = None
    return facts


def demangle(names, cuda_bin):
    """cu++filt over many names at once (one per input line)."""
    if not names:
        return {}
    out = subprocess.run([cuda_tool("cu++filt", cuda_bin)], input="\n".join(names) + "\n",
                         capture_output=True, text=True)
    if out.returncode != 0:
        fail(f"cu++filt failed: {out.stderr.strip()[:400]}")
    lines = out.stdout.splitlines()
    if len(lines) != len(names):
        fail(f"cu++filt returned {len(lines)} lines for {len(names)} names")
    return dict(zip(names, lines))


def split_top_level(text):
    """Comma-separated items outside any <> or () nesting."""
    items, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth -= 1
        elif ch == "," and depth == 0:
            items.append(text[start:i])
            start = i + 1
    items.append(text[start:])
    return [s.strip() for s in items]


def canonical(arg):
    """One template argument in the canonical spelling (module docstring)."""
    arg = re.sub(r"\((?:unsigned )?(?:int|long|short|char|bool|long long)\)", "", arg)
    arg = arg.replace("(bool)", "")
    arg = re.sub(r"\(" + re.escape(NAMESPACE) + r"\w+\)", "", arg)  # (Epilogue)2 -> 2
    arg = arg.replace(NAMESPACE, "")
    arg = re.sub(r"\b(struct|class|enum)\s+", "", arg)
    arg = re.sub(r"\s+", "", arg)
    return arg


def as_bool(arg):
    if arg in ("true", "1"):
        return 1
    if arg in ("false", "0"):
        return 0
    raise ValueError(arg)


def as_sums(arg):
    """rmma_kernel's RmmaSums argument as the key's integer (a bool before #619: the adds)."""
    if arg in ("true", "false"):
        return as_bool(arg)
    if re.fullmatch(r"[0-2]", arg):
        return int(arg)
    raise ValueError(arg)


def template_args(demangled, head):
    """The canonical template arguments of a demangled `head<...>` symbol, or None where the
    symbol does not start with `head` (its `<` included)."""
    if not demangled.startswith(head):
        return None
    depth, end = 1, len(head)
    while end < len(demangled) and depth > 0:
        if demangled[end] == "<":
            depth += 1
        elif demangled[end] == ">":
            depth -= 1
        end += 1
    return [canonical(a) for a in split_top_level(demangled[len(head):end - 1])]


def rmma_key(demangled):
    """The key of an rmma_kernel instance from its demangled name, or None for other symbols."""
    args = template_args(demangled, "void " + NAMESPACE + "rmma_kernel<")
    if args is None:
        return None
    if len(args) != 5:
        fail(f"unexpected rmma_kernel arguments in {demangled}")
    decoder, schedule, epilogue, latency, sums = args
    m = re.fullmatch(r"RmmaSchedule<(\d+),(\d+),(\d+),(\d+),(\d+)>", schedule)
    if not m or not re.fullmatch(r"\d+", epilogue):
        fail(f"unexpected rmma_kernel schedule or epilogue in {demangled}")
    return (decoder, *(int(v) for v in m.groups()), int(epilogue), as_bool(latency),
            as_sums(sums))


def key_tiles(key):
    """The m16n8 tiles one warp of the kernel accumulates: m_tiles * n_tiles, twice under SwiGLU."""
    _, _, _, m_tiles, n_tiles, _, epilogue, _, _ = key
    return m_tiles * n_tiles * (2 if epilogue == EPILOGUE_SWIGLU else 1)


GGML_ENUM = re.compile(r"^\((?:enum\s+)?(?:ggml_type|ggml_prec)\)(-?\d+)$")


def ggml_int(arg):
    """A template argument of ggml's kernels as an integer: `(ggml_type)12`, `32`, `false`."""
    m = GGML_ENUM.match(arg)
    if m:
        return int(m.group(1))
    if arg in ("true", "false"):
        return as_bool(arg)
    return int(arg)


def mmq_key(demangled):
    """The key of a ggml matrix kernel instance, `mul_mat_q<type, J, fallback, prec>` (mmq.cuh;
    a static function, so no namespace): the ggml_type and ggml_prec values as cu++filt spells
    them, the column tile J, the fallback flag. None for other symbols (the stream-k fixup)."""
    args = template_args(demangled, "void mul_mat_q<")
    if args is None:
        return None
    if len(args) != 4:
        fail(f"unexpected mul_mat_q arguments in {demangled}")
    try:
        return tuple(ggml_int(a) for a in args)
    except ValueError:
        fail(f"unexpected mul_mat_q arguments in {demangled}")


VEC_NAMESPACE = "ninferno::ops::ggml_mmq::detail::(anonymousnamespace)::"


def volta_key(demangled, name, n):
    """The key of a Volta substitute kernel (generic_volta_hmma.cu / generic_volta_gemv.cu, in their
    files' anonymous namespace): the format struct (HK45<4>, Q8G32, ...) and the integer template
    arguments (epilogue, column groups or tokens, loads ahead or rows). None for other symbols."""
    unnamed = demangled.replace("(anonymous namespace)", "(anonymousnamespace)")
    args = template_args(unnamed.replace("<unnamed>", "(anonymousnamespace)"),
                         "void " + NAMESPACE + "(anonymousnamespace)::" + name)
    if args is None:
        return None
    if len(args) != n:
        fail(f"unexpected {name} arguments in {demangled}")
    fmt = args[0].split("::")[-1].replace(" ", "")
    ints = []
    for a in args[1:]:
        m = re.search(r"(\d+)$", a)
        if not m:
            fail(f"unexpected {name} arguments in {demangled}")
        ints.append(int(m.group(1)))
    return (fmt, *ints)


def vec_key(demangled):
    """The key of a vector kernel instance (src/ops/generic/ggml_mmq/ggml_vec.cu, #763):
    vec_kernel<type, T, KS, Gated, Bounded> in the file's anonymous namespace, keyed as the
    ggml_type value, the tokens T, the static K KS (0: the runtime K) and the Gated and Bounded flags. None for other
    symbols."""
    unnamed = demangled.replace("(anonymous namespace)", "(anonymousnamespace)")
    args = template_args(unnamed.replace("<unnamed>", "(anonymousnamespace)"),
                         "void " + VEC_NAMESPACE + "vec_kernel<")
    if args is None:
        return None
    if len(args) != 5:
        fail(f"unexpected vec_kernel arguments in {demangled}")
    try:
        key = tuple(ggml_int(a) for a in args)
    except ValueError:
        fail(f"unexpected vec_kernel arguments in {demangled}")
    return key[:3] + tuple(int(v) for v in key[3:])


def vec_mma_key(demangled):
    """The key of a few-row MMA tile of the vector family (ggml_vec.cu, #1162): vec_mma_kernel<type,
    Gated> in the file's anonymous namespace, keyed as the ggml_type value and the Gated flag. None
    for other symbols."""
    unnamed = demangled.replace("(anonymous namespace)", "(anonymousnamespace)")
    args = template_args(unnamed.replace("<unnamed>", "(anonymousnamespace)"),
                         "void " + VEC_NAMESPACE + "vec_mma_kernel<")
    if args is None:
        return None
    if len(args) != 2:
        fail(f"unexpected vec_mma_kernel arguments in {demangled}")
    try:
        key = tuple(ggml_int(a) for a in args)
    except ValueError:
        fail(f"unexpected vec_mma_kernel arguments in {demangled}")
    return key[:1] + (int(key[1]),)


W4A8_SCHEDULE = re.compile(r"W4a8Schedule<(\d+),(\d+),(\d+),(\d+)>")


def w4a8_key(demangled):
    """The key of a W4A8 tile (generic_w4a8.cuh): the codec, the schedule's block_m, block_n,
    warps_m, warps_n, the epilogue, and the variant: w4a8_kernel<C, S, E, Flavor> (flavor, no
    stages or producers) or w4a8_ws_kernel<C, S, E, Stages, Producers> (flavor 0). None for other
    symbols (the activation quantizer)."""
    for name, count in (("w4a8_kernel", 4), ("w4a8_ws_kernel", 5)):
        args = template_args(demangled, "void " + NAMESPACE + name + "<")
        if args is None:
            continue
        m = W4A8_SCHEDULE.fullmatch(args[1]) if len(args) == count else None
        if not m or not all(re.fullmatch(r"\d+", a) for a in args[2:]):
            fail(f"unexpected {name} arguments in {demangled}")
        rest = [int(a) for a in args[2:]]
        variant = (rest[1], 0, 0) if count == 4 else (0, rest[1], rest[2])
        return (args[0], *(int(v) for v in m.groups()), rest[0], *variant)
    return None


def i8_key(demangled):
    """The key of an I8 tile (generic_i8.cu, #613 PR-6): i8_kernel<WT, WN, Stages, Bits, E> in the
    file's anonymous namespace, keyed as its warps along the tokens and the rows, its cp.async
    stages, the code width and the epilogue. None for other symbols (the activation quantizer)."""
    head = "void " + NAMESPACE + "(anonymousnamespace)::i8_kernel<"
    unnamed = demangled.replace("(anonymous namespace)", "(anonymousnamespace)")
    args = template_args(unnamed.replace("<unnamed>", "(anonymousnamespace)"), head)
    if args is None:
        return None
    if len(args) != 5 or not all(re.fullmatch(r"\d+", a) for a in args):
        fail(f"unexpected i8_kernel arguments in {demangled}")
    return tuple(int(a) for a in args)
MOE_NAMESPACE = "ninferno::ops::detail::moe::"
# moe_internal.h Stage: Router 0, GateUp 1, Down 2, Up 3.
MOE_STAGE = re.compile(r"\(" + re.escape(MOE_NAMESPACE) + r"Stage\)(\d+)")
MOE_GATE_UP = 1


def moe_stage(arg):
    """A moe Stage template argument as its integer, `(ninferno::ops::detail::moe::Stage)1` -> 1."""
    m = MOE_STAGE.fullmatch(arg.strip())
    return int(m.group(1)) if m else None


def moe_args(demangled, name):
    """The raw template arguments of a moe kernel, the Stage cast kept for moe_stage, or None."""
    head = "void " + MOE_NAMESPACE + name + "<"
    if not demangled.startswith(head):
        return None
    depth, end = 1, len(head)
    while end < len(demangled) and depth > 0:
        if demangled[end] == "<":
            depth += 1
        elif demangled[end] == ">":
            depth -= 1
        end += 1
    return split_top_level(demangled[len(head):end - 1])


def moe_r8_key(demangled):
    """The key of a routed-expert R8 kernel (src/ops/moe/moe_r8.cuh, #619 step 11):
    moe_r8_kernel<C, R8Schedule<Warps, Rows>, NT, Stage, kPre>, keyed as the codec, the warps and
    rows per warp, the token slots, the stage and kPre. None for other symbols."""
    raw = moe_args(demangled, "moe_r8_kernel")
    if raw is None:
        return None
    stage = moe_stage(raw[3]) if len(raw) == 5 else None
    args = [canonical(a) for a in raw]
    m = R8_SCHEDULE.fullmatch(args[1]) if len(args) == 5 else None
    if not m or stage is None or not re.fullmatch(r"\d+", args[2]):
        fail(f"unexpected moe_r8_kernel arguments in {demangled}")
    return (args[0], *(int(v) for v in m.groups()), int(args[2]), stage, as_bool(args[4]))


def moe_gemm_key(demangled):
    """The key of a routed-expert register-MMA kernel (src/ops/moe/moe_gemm.cuh, #619 step 11):
    moe_gemm_kernel<Decoder, RmmaSchedule<warps_m, warps_k, m_tiles, n_tiles, cluster>, Stage>,
    keyed as the decoder, the schedule's five fields and the stage. None for other symbols."""
    raw = moe_args(demangled, "moe_gemm_kernel")
    if raw is None:
        return None
    stage = moe_stage(raw[2]) if len(raw) == 3 else None
    args = [canonical(a) for a in raw]
    m = re.fullmatch(r"RmmaSchedule<(\d+),(\d+),(\d+),(\d+),(\d+)>", args[1]) if len(args) == 3 else None
    if not m or stage is None:
        fail(f"unexpected moe_gemm_kernel arguments in {demangled}")
    return (args[0], *(int(v) for v in m.groups()), stage)


def moe_r8_products(key):
    """The dp4a products one warp of a routed R8 kernel issues per block, as r8_products: rows x
    row sets (two in the GateUp stage) x token slots, plus the half-min codec's ones sums."""
    nt = key[3]
    return key[2] * nt * (2 if key[4] == MOE_GATE_UP else 1) + (
        nt if key[0] in R8_HALF_MIN_CODECS else 0)


def moe_gemm_tiles(key):
    """The m16n8 tiles one warp of a routed register-MMA kernel accumulates: m_tiles x n_tiles,
    twice in the GateUp stage (gate and up)."""
    return key[3] * key[4] * (2 if key[6] == MOE_GATE_UP else 1)


R8_SCHEDULE = re.compile(r"R8Schedule<(\d+),(\d+)>")


def r8_key(demangled):
    """The key of an R8 decode kernel (generic_r8.cuh, #613 PR-10): r8_kernel<C, R8Schedule<Warps,
    Rows>, NT, E, kPre>, keyed as the codec, the warps and rows per warp, the token slots NT, the
    epilogue and kPre (1: the activation arrives quantized). None for other symbols."""
    args = template_args(demangled, "void " + NAMESPACE + "r8_kernel<")
    if args is None:
        return None
    m = R8_SCHEDULE.fullmatch(args[1]) if len(args) == 5 else None
    if not m or not all(re.fullmatch(r"\d+", a) for a in args[2:4]):
        fail(f"unexpected r8_kernel arguments in {demangled}")
    return (args[0], *(int(v) for v in m.groups()), int(args[2]), int(args[3]), as_bool(args[4]))



# The R8 codecs with kHalfMin (codec_traits.h half_min: Q2_K): per block and token slot the loop
# also takes the code sums of values 0..15 and 16..31 by dp4a against ones (generic_r8.cuh), the
# same eight dp4a a block as one row's product.
R8_HALF_MIN_CODECS = ("W4a8Q2K",)


def r8_products(key):
    """The dp4a products one warp of an R8 kernel issues per block: rows x row sets (two under
    SwiGLU) x token slots, plus one per token slot for a kHalfMin codec's ones sums; what the dp4a
    count is divided by for k_iter."""
    nt = key[3]
    return key[2] * nt * (2 if key[4] == EPILOGUE_SWIGLU else 1) + (
        nt if key[0] in R8_HALF_MIN_CODECS else 0)


GEMMA4_NAMESPACE = "ninferno::ops::"
GEMMA4_GEOMETRY = re.compile(r"(?:ninferno::ops::)?Gemma4Geometry<(\d+),(-?\d+),(\d+)>")


def gemma4_key(demangled):
    """The key of a Gemma 4 attention kernel (src/ops/softmax_attention/gemma4, #830): the
    kernel ("attention", "volta", "volta_tiled"), the head width D, the geometry's group G (0: a
    runtime group) and slice width, the rows (the tile's warp rows WR; the Volta decode instance's
    MaxRows), the key tile Bc, and the attention kernel's Partial, Fp8 and Chain flags (0 for the
    Volta kernels). None for other symbols (the combine and copy kernels)."""
    # gemma4_attention_thin_kernel (thin_decode.cu): the same tile in fewer registers, launched in
    # the place of the instance of its arguments.
    args = next((a for a in (template_args(demangled, "void " + GEMMA4_NAMESPACE + name + "<")
                             for name in ("gemma4_attention_kernel", "gemma4_attention_thin_kernel"))
                 if a is not None), None)
    if args is not None:
        m = GEMMA4_GEOMETRY.fullmatch(args[0]) if len(args) == 6 else None
        if not m or not all(re.fullmatch(r"\d+|true|false", a) for a in args[1:]):
            fail(f"unexpected gemma4_attention_kernel arguments in {demangled}")
        wr, bc = int(args[1]), int(args[2])
        return ("attention", *(int(v) for v in m.groups()), wr, bc,
                *(as_bool(a) for a in args[3:]))
    for name, kind in (("gemma4_volta_decode_tiled_kernel", "volta_tiled"),
                       ("gemma4_volta_decode_kernel", "volta")):
        head = "void " + GEMMA4_NAMESPACE + "detail::(anonymousnamespace)::" + name + "<"
        # cu++filt spells the anonymous namespace "<unnamed>"; other demanglers
        # "(anonymous namespace)".
        unnamed = demangled.replace("(anonymous namespace)", "(anonymousnamespace)")
        args = template_args(unnamed.replace("<unnamed>", "(anonymousnamespace)"), head)
        if args is None:
            continue
        if len(args) != 2 or not all(re.fullmatch(r"\d+", a) for a in args):
            fail(f"unexpected {name} arguments in {demangled}")
        return (kind, int(args[0]), 0, 0, int(args[1]), 0, 0, 0, 0)
    return None


class Family:
    """One kernel family of the snapshot: how its symbols are told apart and keyed, the columns
    of its key (the first spelled as text where `text_key`, the others integers), the m16n8 tiles
    k_iter divides a warp's MMA work by, and whether its rows carry the pipe counts."""

    def __init__(self, name, key_columns, key_of, needle, tiles, pipes, text_key, loop=True,
                 marker=None, prologue=None, waits=False, producer=None, emulated=False,
                 inflight=False, archs=None, streamed=False):
        # The C++ reader takes the loads in flight ahead of the producer loop, the columns line
        # lists them after it: a family carries one or the other (kernel_facts.cpp asserts it).
        assert not (inflight and producer), name
        self.name = name
        # The archs whose snapshot holds the family (None: every arch): Volta's substitutes of
        # the register MMA run on sm_70 alone (the HMMA kernel's body traps elsewhere,
        # NINFERNO_HMMA884; the GEMVs compile everywhere and are routed on sm_70 alone).
        self.archs = archs
        # Whether its rows carry the K loop's global loads in flight a lane
        # (sass_counts.INFLIGHT_FIELDS) after the wait classes: the vec section (#1185), whose
        # instances ptxas compiles to registers that set how many of a row's loads stay in flight.
        self.inflight = inflight
        # Whether its rows carry the K loop's weight loads in flight after the schedule
        # (sass_counts.STREAM_FIELDS): the register-MMA rows (#1196), a family without pipe counts.
        assert not (streamed and pipes), name
        self.streamed = streamed
        # Whether its loop calls the emulated MMA on sm_70 (NINFERNO_FMA_MMA): the int8
        # mma_s8_dp4a_call of the W4A8 tiles (#787) and the BF16 / F16 mma_*_fma_call of the
        # register-MMA and grouped MoE loops (#762), which that image's SASS prints unresolved
        # (emulated_calls). The dp4a loops (r8, moer8), the int8 mma.sync of i8 (compiled
        # below sm_80 out) and ggml's mmq never call it; gemma4's tiles do, but that family's loop
        # is not counted (loop=False): it needs the flag the day its loop is.
        self.emulated = emulated
        # (marker, excluded) of the producer warps' loop, written as the PRODUCER_FIELDS after
        # the wait classes (sass_counts.loop_counts): BAR, and no MMA or dp4a in the loop, the
        # w4a8 producer-warp tile's loop (#613 PR-6); the classic tile's rows carry it as zeros.
        # A tile with producer warps (the key's last field) must have exactly one such loop.
        self.producer = producer
        # Whether its rows carry the iteration's wait classes (sass_counts.WAIT_FIELDS) after the
        # pipe counts: the mmq and w4a8 sections (#613 PR-5).
        self.waits = waits
        # The opcode that marks the counted loop where the kernel has no tensor-core MMA
        # (sass_counts.loop_counts): IDP, the dp4a of the R8 kernels.
        self.marker = marker
        # The opcode that marks a second counted loop, written as the PROLOGUE_FIELDS after the
        # pipe counts: F2I, the R8 kernels' activation quantizer.
        self.prologue = prologue
        # Whether the SASS pass counts its loop: a family whose price reads its resources alone
        # (the CTAs an SM holds) is a resources-only section, schema 1's columns.
        self.loop = loop
        self.key_columns = key_columns
        self.key_of = key_of
        self.needle = needle
        self.tiles = tiles
        self.pipes = pipes
        self.text_key = text_key
        self.row_head = ("family",) + key_columns + RESOURCE_COLUMNS

    def schema_columns(self):
        """{schema: (columns, loop fields)}: the resources alone (1), and the loop (4; with the
        pipe counts for a family that carries them)."""
        loop = sass_counts.COLUMNS + (sass_counts.PIPE_FIELDS if self.pipes else ()) + (
            sass_counts.WAIT_FIELDS if self.pipes and self.waits else ()) + (
            sass_counts.PRODUCER_FIELDS if self.pipes and self.waits and self.producer else ()) + (
            sass_counts.INFLIGHT_FIELDS if self.pipes and self.waits and self.inflight else ()) + (
            sass_counts.PROLOGUE_FIELDS if self.pipes and self.prologue else ())
        return {1: (self.row_head, 0), 4: (self.row_head + loop, len(loop))}

    def parse_key(self, fields):
        return tuple(v if i == 0 and self.text_key else int(v) for i, v in enumerate(fields))


# The families in the order a snapshot holds them: the register-MMA kernels first (the file's
# header and rows, as schema 4 has them), then one section each (`family <name>`, render_section,
# #785): ggml's matrix kernel and the W4A8 tiles, with the pipe counts. Their k_iter is the warp's
# MMA work per iteration over one m16n8 tile (m x n x k / 128): 32 J for an MMQ unit (one 128-row x
# J-column tile over 256 K on 8 warps), (block_m / warps_m) x (block_n / warps_n) for a W4A8 K
# tile of 128.
FAMILIES = {
    FAMILY: Family(FAMILY, KEY_COLUMNS, lambda d: rmma_key(d), "rmma_kernel", key_tiles, False,
                   True, emulated=True, streamed=True),
    "mmq": Family("mmq", ("type", "J", "fallback", "prec"), lambda d: mmq_key(d), "mul_mat_q",
                  lambda key: 1, True, False, waits=True),
    "w4a8": Family("w4a8", ("codec", "block_m", "block_n", "warps_m", "warps_n", "epilogue",
                            "flavor", "stages", "producers"), lambda d: w4a8_key(d), "w4a8_",
                   lambda key: 1, True, True, waits=True,
                   producer=("BAR", sass_counts.MMA_OPCODES + ("IDP",)), emulated=True),
    "gemma4": Family("gemma4", ("kernel", "D", "G", "slice", "rows", "Bc", "partial", "fp8",
                                "chain"), lambda d: gemma4_key(d), "gemma4_", lambda key: 1,
                     False, True, loop=False),
    "r8": Family("r8", ("codec", "warps", "rows", "nt", "epilogue", "pre"), lambda d: r8_key(d),
                 "r8_kernel", lambda key: r8_products(key), True, True, marker="IDP",
                 prologue="F2I"),
    "i8": Family("i8", ("WT", "WN", "stages", "bits", "epilogue"), lambda d: i8_key(d),
                 "i8_kernel", lambda key: 1, True, False, waits=True),
    "moer8": Family("moer8", ("codec", "warps", "rows", "nt", "stage", "pre"),
                    lambda d: moe_r8_key(d), "moe_r8_kernel", lambda key: moe_r8_products(key),
                    True, True, marker="IDP", prologue="F2I"),
    "moegemm": Family("moegemm", ("decoder", "warps_m", "warps_k", "m_tiles", "n_tiles",
                                  "cluster", "stage"), lambda d: moe_gemm_key(d),
                      "moe_gemm_kernel", lambda key: moe_gemm_tiles(key), True, True,
                      waits=True, emulated=True),
    "vec": Family("vec", ("type", "T", "KS", "gated", "bounded"), lambda d: vec_key(d),
                  "vec_kernel", lambda key: 2 * key[1], True, False, marker="IDP", waits=True,
                  inflight=True),
    "vecmma": Family("vecmma", ("type", "gated"), lambda d: vec_mma_key(d), "vec_mma_kernel",
                     lambda key: 1, True, False),
    # Volta's substitutes of the register MMA (generic_volta_hmma.cu, generic_volta_gemv.cu,
    # #1165): sm_70 alone. tiles 1: an iteration is one 256-value superblock of the warp's rows.
    "vhmma": Family("vhmma", ("fmt", "E", "NG", "ahead"),
                    lambda d: volta_key(d, "volta_hmma_kernel<", 4), "volta_hmma_kernel",
                    lambda key: 1, True, True, waits=True, archs=("70",)),
    "vgemv": Family("vgemv", ("fmt", "E", "NT"),
                    lambda d: volta_key(d, "volta_kquant_gemv_kernel<", 3),
                    "volta_kquant_gemv_kernel", lambda key: 1, True, True, waits=True,
                    archs=("70",)),
    "vgemvr": Family("vgemvr", ("fmt", "E", "NT", "R"),
                     lambda d: volta_key(d, "volta_kquant_gemv_rows_kernel<", 4),
                     "volta_kquant_gemv_rows_kernel", lambda key: 1, True, True, waits=True,
                     archs=("70",)),
}
SECTION_FAMILIES = tuple(f for f in FAMILIES if f != FAMILY)
GGML_Q2_K = 10  # the ggml_type value of Q2_K (third_party/ggml-quants/include/ggml.h)
MMQ_UNIT_K = 256  # MMQ_ITER_K (mmq.cuh): the K one iteration of the unit's loop covers
MMQ_WARPS = 8
MMQ_ROWS = 128


def extract_resources(binary, cuda_bin, dump=None, families=(FAMILY,)):
    """({family: {arch: {key: (registers, stack, local, shared)}}}, {arch: {mangled: (family,
    key)}}) of the binary's kernels of `families`. A kernel that appears in two images of one arch
    (a template instantiated in two units) must agree."""
    usage = resource_usage(binary, cuda_bin, dump)
    wanted = [FAMILIES[f] for f in families]
    picked = [u for u in usage if any(f.needle in u[1] for f in wanted)]
    names = demangle(sorted({name for _, name, _ in picked}), cuda_bin)
    rows, keys = {f: {} for f in families}, {}
    for arch, name, value in picked:
        for family in wanted:
            key = family.key_of(names[name]) if family.needle in name else None
            if key is None:
                continue
            per_arch = rows[family.name].setdefault(arch, {})
            if key in per_arch and per_arch[key] != value:
                fail(f"{name} appears twice in {arch} of {binary or dump} with different "
                     f"resources {per_arch[key]} and {value}")
            per_arch[key] = value
            keys.setdefault(arch, {})[name] = (family.name, key)
            break
    return rows, keys


SASS_BATCH = 256
# The longest --function list handed to cuobjdump: a Windows command line holds 32 767 characters
# in all, and 256 mangled rmma names run to 38 KB.
SASS_BATCH_CHARS = 24000


def name_batches(names, batch=SASS_BATCH, max_chars=SASS_BATCH_CHARS):
    """`names` cut into lists of at most `batch` names whose comma-joined length stays within
    `max_chars` (a single longer name is a batch of its own); batch 0: one batch of everything."""
    if batch <= 0:
        return [list(names)]
    out, current, length = [], [], 0
    for name in names:
        if current and (len(current) >= batch or length + 1 + len(name) > max_chars):
            out.append(current)
            current, length = [], 0
        current.append(name)
        length += len(name) + (1 if length else 0)
    if current:
        out.append(current)
    return out


def memory_available_kib():
    """Memory this process may still take, in KiB: MemAvailable, under the cgroup's limit where one
    is set (a container sees the host's /proc/meminfo); None where neither can be read."""
    free = None
    if sys.platform == "win32":  # the Windows build PC's release check (no /proc)
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong),
                        ("avail_virtual", ctypes.c_ulonglong),
                        ("avail_extended", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.avail_phys // 1024
        return None
    try:
        with open("/proc/meminfo") as f:
            free = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        pass
    # The process's own cgroup (/proc/self/cgroup: "0::/path" for v2, "N:...memory...:/path" for
    # v1), and each ancestor up to the root: a nested cgroup holds the limit the root lacks
    # (codex on #1328).
    places = []
    try:
        with open("/proc/self/cgroup") as f:
            for line in f:
                parts = line.rstrip("\n").split(":", 2)
                if len(parts) != 3:
                    continue
                if parts[0] == "0" and parts[1] == "":
                    places.append(("/sys/fs/cgroup", parts[2], "memory.max", "memory.current"))
                elif "memory" in parts[1].split(","):
                    places.append(("/sys/fs/cgroup/memory", parts[2], "memory.limit_in_bytes",
                                   "memory.usage_in_bytes"))
    except OSError:
        pass
    for root, path, limit_file, used_file in places:
        path = path.strip("/")
        while True:
            directory = os.path.join(root, path) if path else root
            try:
                with open(os.path.join(directory, limit_file)) as f:
                    limit = f.read().strip()
                with open(os.path.join(directory, used_file)) as f:
                    used = int(f.read().strip())
            except (OSError, ValueError):
                limit = None
            # v1 writes "no limit" as a huge number
            if limit is not None and limit != "max" and int(limit) < (1 << 60):
                room = max(0, int(limit) - used) // 1024
                free = room if free is None else min(free, room)
            if not path:
                break
            path = os.path.dirname(path)
    return free


def sass_jobs():
    """How many cuobjdump batches run at once: NINFERNO_SASS_JOBS (at most 16), else one per two CPU threads,
    at most one per 2 GB of the memory available beyond an 8 GB reserve (a batch's nvdisasm holds
    about 1.5 GB; a build beside the check needs the rest, the l2080 OOM of #1006), between 1 and
    8; 2 where the memory cannot be read."""
    given = os.environ.get("NINFERNO_SASS_JOBS")
    if given:
        if not given.isdigit() or int(given) < 1:
            fail(f"NINFERNO_SASS_JOBS={given!r}: a positive integer")
        return min(int(given), 16)
    jobs = max(1, (os.cpu_count() or 2) // 2)
    free = memory_available_kib()
    if free is None:
        return min(jobs, 2)
    return max(1, min(jobs, (free - (8 << 20)) // (2 << 20), 8))


def run_sass(command, binary, running):
    """One cuobjdump -sass run whose output goes to a temporary file (returned, at its start);
    the process stays in `running` while it runs, so a consumer that stops can kill it."""
    out = tempfile.TemporaryFile(mode="w+", errors="replace")
    # stderr goes to a file, not a pipe: a pipe nobody drains would stall cuobjdump once its
    # warnings (a function absent from one image) fill it.
    with tempfile.TemporaryFile(mode="w+", errors="replace") as errors:
        try:
            proc = subprocess.Popen(command, stdout=out, stderr=errors, text=True,
                                    errors="replace")
        except OSError as error:
            out.close()
            fail(f"cannot run cuobjdump ({error}); the command line was "
                 f"{len(' '.join(command))} characters")
        running.add(proc)
        if None in running:  # started after the reader stopped and killed the others
            proc.kill()
        try:
            code = proc.wait()
        finally:
            running.discard(proc)
        if code != 0:
            out.close()
            if None in running:  # killed: the reader stopped, nothing to report
                return None
            errors.seek(0)
            fail(f"cuobjdump -sass failed on {binary}: {errors.read().strip()[:400]}")
    out.seek(0)
    return out


def sass_lines(binary, cuda_bin, arch, sass_dump=None, names=None, batch=SASS_BATCH, jobs=None):
    """The lines of `cuobjdump -sass` for one image of the binary, or of a saved dump.
    With `names` (the mangled functions wanted) and a batch size, cuobjdump is run per batch with
    --function: disassembling a whole linked image at once holds the image's worth of state
    (nvdisasm took 26 GB on a 370 MB relocatable sm_75 binary and was killed on a 30 GB host),
    per batch it stays near 1.5 GB at about a quarter of a second per function, nearly all of it
    one nvdisasm start per function on one thread; so the batches run `jobs` at a time
    (sass_jobs()), at most one more finished ahead of the reader (their outputs wait in temporary
    files), and are read back in batch order. A reader that stops early kills the runs left.
    Batch 0 streams the whole image in one run (faster where the memory is there)."""
    if sass_dump:
        with open(sass_dump, errors="replace") as f:
            yield from f
        return
    tool = cuda_tool("cuobjdump", cuda_bin)
    if not names or batch <= 0:
        with run_sass([tool, "-sass", "-arch", arch, binary], binary, set()) as out:
            yield from out
        return
    commands = [[tool, "-sass", "-arch", arch, "-fun", ",".join(chunk), binary]
                for chunk in name_batches(names, batch)]
    jobs = max(1, min(jobs or sass_jobs(), len(commands)))
    running = set()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=jobs)
    pending = collections.deque()
    try:
        for command in commands[:jobs + 1]:
            pending.append(pool.submit(run_sass, command, binary, running))
        queued = jobs + 1
        while pending:
            with pending.popleft().result() as out:
                if queued < len(commands):
                    pending.append(pool.submit(run_sass, commands[queued], binary, running))
                    queued += 1
                yield from out
    finally:
        running.add(None)  # the runs left are killed, not failed
        for future in pending:
            future.cancel()
        for proc in [proc for proc in list(running) if proc is not None]:
            proc.kill()
        pool.shutdown(wait=True)
        for future in pending:
            if future.done() and not future.cancelled() and future.exception() is None:
                if future.result() is not None:
                    future.result().close()


def calls_emulated_mma(keys):
    """Whether `keys` ({mangled: (family, key)}) holds a kernel of a family whose loop calls the
    emulated MMA on sm_70 (Family.emulated: rmma, w4a8, moegemm)."""
    return any(FAMILIES[f].emulated for f, _ in keys.values())


def elf_text_lines(binary, cuda_bin, arch):
    """The lines of `cuobjdump -elf -arch ARCH BINARY`: every section of every image as text, one
    thread (over an hour for a Windows sm_70 engine). Kept to check cubin_relocation_lines
    against (NINFERNO_FACTS_ELF_TEXT=1)."""
    command = [cuda_tool("cuobjdump", cuda_bin), "-elf", "-arch", arch, binary]
    with tempfile.TemporaryFile(mode="w+", errors="replace") as errors:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True,
                                errors="replace", bufsize=1 << 20)
        yield from proc.stdout
        if proc.wait() != 0:
            errors.seek(0)
            fail(f"cuobjdump -elf failed on {binary}: {errors.read().strip()[:400]}")


def cubin_relocations(data):
    """[(section name, [(offset, symbol name)])] of one ELF64 cubin's `.rel.text.<function>`
    sections, in section order, each entry's symbol read from the symbol table the section links
    (its sh_link) and that table's string table. Every REL or RELA entry counts, as `cuobjdump -elf`
    lists them."""
    if data[:4] != b"\x7fELF" or data[4] != 2:
        raise ValueError("not an ELF64 cubin")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if shoff and (shnum == 0 or shstrndx == 0xFFFF):
        # Extended numbering (an image of 65 280 sections or more: a whole engine's kernels): the
        # count is section 0's sh_size, the section-name table's index its sh_link.
        first = struct.unpack_from("<IIQQQQIIQQ", data, shoff)
        shnum = shnum or first[5]
        shstrndx = first[6] if shstrndx == 0xFFFF else shstrndx
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]

    def name_at(table, offset):
        start = sections[table][4] + offset
        return data[start:data.index(b"\0", start)].decode("utf-8", "replace")

    out = []
    for name_off, sh_type, _, _, offset, size, link, _, _, entsize in sections:
        name = name_at(shstrndx, name_off)
        if not name.startswith(".rel.text.") or sh_type not in (4, 9):  # SHT_RELA, SHT_REL
            continue
        entsize = entsize or (24 if sh_type == 4 else 16)
        symtab = sections[link]
        strtab = symtab[6]
        entries = []
        for at in range(offset, offset + size, entsize):
            r_offset, r_info = struct.unpack_from("<QQ", data, at)
            st_name, = struct.unpack_from("<I", data, symtab[4] + (r_info >> 32) * (symtab[9] or 24))
            entries.append((r_offset, name_at(strtab, st_name)))
        out.append((name, entries))
    return out


def cubin_relocation_lines(binary, cuda_bin, arch):
    """The `.rel.text.<function>` sections of BINARY's ARCH images, as the lines of
    `cuobjdump -elf` that sass_counts.relocation_calls reads (".section .rel.text.<function>", then
    "0x<offset> <symbol> R_CUDA_"), from the images `cuobjdump -xelf all` writes out (seconds; the
    text dump of a whole sm_70 engine is one thread for over an hour on Windows), the ARCH images
    only (-arch: a multi-arch binary's other images are not written). The images are read in
    cuobjdump's order (<binary>.<n>.<arch>.cubin)."""
    tool = cuda_tool("cuobjdump", cuda_bin)
    # A scanner holding a just-written cubin must not fail a check that passed (Windows).
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        with tempfile.TemporaryFile(mode="w+", errors="replace") as errors:
            code = subprocess.call([tool, "-arch", arch, "-xelf", "all", os.path.abspath(binary)],
                                   cwd=work, stdout=subprocess.DEVNULL, stderr=errors)
            if code != 0:
                errors.seek(0)
                fail(f"cuobjdump -xelf failed on {binary}: {errors.read().strip()[:400]}")
        suffix = f".sm_{str(arch).removeprefix('sm_')}.cubin"
        images = [n for n in os.listdir(work) if n.endswith(suffix)]
        if not images:
            fail(f"cuobjdump -xelf wrote no {suffix} image of {binary}")

        def ordinal(n):
            m = re.search(r"\.(\d+)" + re.escape(suffix) + "$", n)
            return int(m.group(1)) if m else 0
        lines = []
        for image in sorted(images, key=ordinal):
            with open(os.path.join(work, image), "rb") as f:
                lines.extend(relocation_lines(f.read()))
    return lines


def relocation_lines(data):
    """One cubin's `.rel.text.<function>` sections (cubin_relocations) as `cuobjdump -elf` lines."""
    lines = []
    for section, entries in cubin_relocations(data):
        lines.append(f".section {section}\n")
        lines.extend(f"    0x{off:08x}  {sym}  R_CUDA_\n" for off, sym in entries)
    return lines


def emulated_calls(binary, cuda_bin, arch, keys, sass_dump=None):
    """relocation_calls of the image where its kernels call the emulated MMA (sm_70,
    NINFERNO_FMA_MMA: the int8 mma_s8_dp4a_call of the w4a8 tiles, #787, and the BF16 / F16
    mma_*_fma_call of the register-MMA and grouped MoE loops, #762): its SASS prints those calls
    unresolved. None elsewhere, for a saved dump (its relocations are not in it), and where `keys`
    holds no family whose loop calls it (a per-family extraction of such a family must still
    resolve them, or its loops count no MMA; one of the dp4a families needs none)."""
    if sass_dump or not str(arch).endswith("70"):
        return None
    if not calls_emulated_mma(keys):
        return None
    if os.environ.get("NINFERNO_FACTS_ELF_TEXT") == "1":  # the text dump, for comparing the two paths
        calls = sass_counts.relocation_calls(elf_text_lines(binary, cuda_bin, arch))
    else:
        calls = sass_counts.relocation_calls(cubin_relocation_lines(binary, cuda_bin, arch))
    # A build whose relocations name no emulated MMA would give every such row k_iter 0 again
    # (#1006's first data): refuse it rather than write it.
    if not any(sass_counts.EMULATED_MMA.search(sym) for per in calls.values() for sym in per.values()):
        fail(f"no call to the emulated MMA in the {arch} image's relocations of {binary}")
    return calls


def extract_counts(binary, cuda_bin, arch, keys, sass_dump=None, batch=SASS_BATCH):
    """{(family, key): LoopCounts} of the kernels `keys` ({mangled: (family, key)}) of one image,
    from its SASS. A kernel disassembled twice in the image (two units) must agree."""
    counts = {}
    lines = sass_lines(binary, cuda_bin, arch, sass_dump, sorted(keys), batch)
    calls = emulated_calls(binary, cuda_bin, arch, keys, sass_dump)
    if sass_dump and str(arch).endswith("70") and calls_emulated_mma(keys):
        fail("an sm_70 extraction of the emulated-MMA families needs the binary: a saved SASS "
             "dump has no relocations, so its emulated MMA calls would count as no MMA")
    for name, body in sass_counts.iter_functions(lines, lambda n: n in keys, calls):
        fk = keys[name]
        family = FAMILIES[fk[0]]
        # A tile without producer warps (the key's last field 0) has no producer loop: its
        # producer fields are zeros. Its staging may still be a loop of its own that holds a BAR and
        # no MMA (the sm_70 tile, built from dp4a on every warp, stages its operands that way, #787),
        # which is not a producer warps' loop and is not looked for. Nor is one in a producer-warp
        # tile whose body holds no tensor-core MMA: on sm_70 that tile's int8 MMA is emulated by
        # calls, so its MMA warps' loop holds no MMA either and cannot be told from the producers'
        # (#787). With the image's relocations the calls count as the MMA (EMULATED_MMA, #1006),
        # so on sm_70 the MMA warps' loop holds MMAs and the producer loop is looked for as on the
        # other archs; without an MMA in the body the producer fields stay zeros. The tile is never
        # selected on sm_70 (format_requires.h kW4a8WsTunedArch: sm_89 and sm_120).
        has_mma = any(sass_counts.base_opcode(line[2]) in sass_counts.MMA_OPCODES for line in body)
        producer = (family.producer
                    if family.producer is not None and fk[1][-1] > 0 and has_mma else None)
        c = sass_counts.loop_counts(body, family.tiles(fk[1]), family.marker, family.prologue,
                                    producer).with_pipes(
            family.pipes, family.prologue is not None, family.waits, family.producer is not None,
            family.inflight).with_streamed(family.streamed)
        if calls is not None and family.emulated and c.mma == 0:
            fail(f"{name}: an sm_70 {fk[0]} loop with no MMA (no emulated call resolved)")
        if producer is not None and c.prod_loops != 1:
            fail(f"{name}: {c.prod_loops} producer loops in a tile with {fk[1][-1]} producer warps")
        if fk in counts and counts[fk] != c:
            fail(f"{name} is disassembled twice in {arch} with different loops {counts[fk]} "
                 f"and {c}")
        counts[fk] = c
    return counts


def extract_families(binary, cuda_bin, arch, dump=None, sass_dump=None, families=(FAMILY,),
                     sass_families=(FAMILY,), batch=SASS_BATCH):
    """{family: {key: (registers, stack, local, shared, LoopCounts)}} of one image of the binary
    (`arch`: the label, "89") for `families`; the LoopCounts is None outside `sass_families`."""
    rows, keys = extract_resources(binary, cuda_bin, dump, families)
    image = image_arch({a: None for per in rows.values() for a in per}, arch)
    resources = {f: rows[f].get(image, {}) for f in families}
    wanted = {n: fk for n, fk in keys.get(image, {}).items() if fk[0] in sass_families}
    counts = extract_counts(binary, cuda_bin, image, wanted, sass_dump, batch) if wanted else {}
    out = {}
    for f in families:
        if f not in sass_families:
            out[f] = {k: (*v, None) for k, v in resources[f].items()}
            continue
        missing = sorted(k for k in resources[f] if (f, k) not in counts)
        if missing:
            fail(f"{len(missing)} {f} kernels of {image} have resources but no SASS, first "
                 f"{row_key(missing[0])}")
        out[f] = {k: (*v, counts[(f, k)]) for k, v in resources[f].items()}
    return out


def extract_rows(binary, cuda_bin, arch, dump=None, sass_dump=None, sass=True,
                 batch=SASS_BATCH):
    """{key: (registers, stack, local, shared, LoopCounts)} of one image's register-MMA kernels
    (`arch`: the label, "89"); the LoopCounts is None under sass=False."""
    return extract_families(binary, cuda_bin, arch, dump, sass_dump, (FAMILY,),
                            (FAMILY,) if sass else (), batch)[FAMILY]


def loop_audit(rows):
    """Lines naming what the loop finder could not settle: kernels without a loop, with several
    candidate loops, and decoders whose rows disagree on k_iter (one decoder has one kRun, so one
    loop iteration covers one K count in every schedule, epilogue and variant)."""
    out = []
    none = [k for k, v in rows.items() if v[4] is not None and v[4].loops == 0]
    several = [k for k, v in rows.items() if v[4] is not None and v[4].loops > 1]
    if none:
        out.append(f"{len(none)} kernels without a K loop, first {row_key(none[0])}")
    if several:
        out.append(f"{len(several)} kernels with several candidate loops, first "
                   f"{row_key(several[0])}")
    by_decoder = {}
    for k, v in rows.items():
        if v[4] is not None:
            by_decoder.setdefault(k[0], set()).add(v[4].k_iter)
    for decoder, k_iters in sorted(by_decoder.items()):
        if len(k_iters) > 1:
            out.append(f"{decoder}: k_iter differs across its kernels: "
                       f"{', '.join(str(k) for k in sorted(k_iters))}")
    loops = [v[4] for v in rows.values() if v[4] is not None]
    unscheduled = sum(1 for c in loops if not c.scheduled)
    if unscheduled and unscheduled < len(loops):
        out.append(f"{unscheduled} of {len(loops)} kernels have no control codes")
    for k, v in sorted(rows.items()):
        if v[4] is not None and v[4].schedule_problems():
            out.append(f"{row_key(k)}: {'; '.join(v[4].schedule_problems())}")
            break
    return out


# The most instructions an MMQ kernel ggml_mmq_internal.cuh compiles empty may hold (family_audit).
MMQ_EMPTY_INSTRUCTIONS = 64


# The few-row MMA tile's k_iter (family_audit): one m16n8 tile a warp over a 256-value super-block.
VEC_MMA_K_ITER = 256
# The I8 tile's k_iter (family_audit): 32 m16n8 tiles a warp over one 64-value K group.
I8_K_ITER = 32 * 64


def family_audit(family, rows, arch=""):
    """loop_audit for a section family's rows (#785): lines naming the kernels whose counted
    iteration is not the unit the family's price reads. ggml's matrix kernel: one or two
    candidate loops (its stream-k body holds the unit's loop twice, with and without the fixup
    write; the heavier is counted), four CTA barriers per iteration (two y-tile halves, each
    loaded, synchronised, multiplied, synchronised), and k_iter 32 J (MMQ_ROWS x J outputs on
    MMQ_WARPS warps over MMQ_UNIT_K values, per m16n8 tile); a kernel without a loop only at the
    80- and 96-column widths, which ggml_mmq_internal.cuh compiles empty where the generation
    does not take them. The W4A8 tiles: one loop, k_iter (block_m / warps_m) x (block_n /
    warps_n), and two CTA barriers per K tile (the classic tile's __syncthreads pair; the
    producer-warp tile's consumers wait on a full stage and mark it empty). Q2_K's k_iter is
    above its unit's in both families (5 / 4 of it: its min term, a scale and a min per 16
    values, takes MMAs of its own that advance no K, which the ones-register search of
    sass_counts.py does not tell apart). The R8 decode kernels: one loop marked by its dp4a,
    no CTA barrier and no MMA in it, and one F2I-marked quantizer loop where pre is 0, none
    where it is 1."""
    out = []
    for k, v in sorted(rows.items()):
        c = v[4]
        if c is None:
            continue
        problems = []
        if family == "mmq":
            J = k[1]
            if c.loops == 0:
                # Only the widths compiled empty may lack the loop; any other is a failed audit.
                # An empty kernel is its guard and exit: no CTA barrier and a few dozen
                # instructions (25-31 on sm_80, sm_90, sm_100), where a matrix kernel whose loop
                # went unfound holds thousands and its barriers outside the loop (#827). None
                # counted at all is a flow sass_counts could not follow, not an empty kernel.
                if J not in (80, 96):
                    out.append(f"{family} {row_key(k)}: no K loop")
                elif c.scheduled and (c.outside_bar or
                                      not 0 < c.outside_total <= MMQ_EMPTY_INSTRUCTIONS):
                    out.append(f"{family} {row_key(k)}: no K loop, and not empty "
                               f"({c.outside_total} instructions, {c.outside_bar} barriers)")
                continue
            if c.loops > 2:
                problems.append(f"{c.loops} candidate loops")
            if c.bar != 4:
                problems.append(f"{c.bar} barriers in the iteration")
            want = MMQ_ROWS * J * MMQ_UNIT_K // (MMQ_WARPS * 128)
            if c.k_iter < want or (k[0] != GGML_Q2_K and c.k_iter != want):
                problems.append(f"k_iter {c.k_iter}, not {want}")
        elif family == "w4a8":
            _, bm, bn, wm, wn = k[:5]
            want = (bm // wm) * (bn // wn)
            if c.loops != 1:
                problems.append(f"{c.loops} candidate loops")
            if c.k_iter < want or (k[0] != "W4a8Q2K" and c.k_iter != want):
                problems.append(f"k_iter {c.k_iter}, not {want}")
            if c.bar != 2:
                problems.append(f"{c.bar} barriers in the iteration")
        elif family == "i8":
            # One K loop of int8 MMAs a cp.async stage (one 64-value group), one CTA barrier in it,
            # and k_iter 2048: a warp's 64 x 64 output is 32 m16n8 tiles over the group's 64 K
            # values (32 x 64). Below sm_80 the kernels are compiled empty: no loop, a few
            # instructions, no barrier.
            if c.loops == 0:
                if c.scheduled and (c.outside_bar or
                                    not 0 < c.outside_total <= MMQ_EMPTY_INSTRUCTIONS):
                    out.append(f"{family} {row_key(k)}: no K loop, and not empty "
                               f"({c.outside_total} instructions, {c.outside_bar} barriers)")
                continue
            if c.loops != 1:
                problems.append(f"{c.loops} candidate loops")
            if c.bar != 1:
                problems.append(f"{c.bar} barriers in the iteration")
            if c.k_iter != I8_K_ITER:
                problems.append(f"k_iter {c.k_iter}, not {I8_K_ITER}")
        elif family == "r8":
            # One loop of dp4a per lane and group, no CTA barrier in it (the activation is in
            # shared memory before the loop starts) and no MMA.
            if c.loops != 1:
                problems.append(f"{c.loops} candidate loops")
            if c.bar != 0:
                problems.append(f"{c.bar} barriers in the iteration")
            if c.mma != 0:
                problems.append(f"{c.mma} MMAs in the iteration")
            if c.k_iter <= 0:
                problems.append("no K count from the dp4a")
            # The activation quantizer: one F2I loop where the kernel quantizes (pre 0), none
            # where it reads a quantized activation (pre 1).
            if c.pro_loops != (0 if k[5] else 1):
                problems.append(f"{c.pro_loops} quantizer loops (pre {k[5]})")
        elif family == "vec":
            # ggml's vector kernels: a loop marked by its dp4a (the gated T 1 instances on sm_100 /
            # sm_120a have three candidates; the heaviest is counted), no MMA, k_iter 1024 for the
            # runtime K or KS unrolled (above it for Q2_K and IQ1_M, whose activation sums take
            # dp4a of their own). A row of unknown flow (no loop and nothing outside it) is said
            # as such and not held to the rest.
            if c.loops == 0 and c.outside_total == 0:
                out.append(f"vec {row_key(k)}: unknown flow (an indirect branch): no counts")
                continue
            want = k[2] if k[2] else 1024
            if c.loops < 1:
                problems.append("no K loop")
            if c.mma != 0:
                problems.append(f"{c.mma} MMAs in the iteration")
            if k[0] in (10, 29) and 0 < c.k_iter < want:
                problems.append(f"k_iter {c.k_iter}, under {want}")
            elif k[0] not in (10, 29) and c.k_iter != want:
                problems.append(f"k_iter {c.k_iter}, not {want}")
        elif family == "vecmma":
            # The few-row MMA tiles: one K loop of int8 MMAs, no CTA barrier in it (the warps
            # meet once, after the loop), and k_iter VEC_MMA_K_ITER: a warp's one m16n8 tile over
            # one 256-value super-block (eight k32 MMAs, or sixteen k16 for Q6_K). Below sm_80 the
            # MMA is a trap stand-in (no route launches it, route_requires): a loop with no MMA,
            # not held to the rest.
            if c.mma == 0 and int(re.match(r"\d*", str(arch)).group() or 0) < 80:
                continue
            if c.mma == 0:
                problems.append("no MMA in the loop on sm_80 or later")
            if c.loops != 1:
                problems.append(f"{c.loops} candidate loops")
            if c.bar != 0:
                problems.append(f"{c.bar} barriers in the iteration")
            if c.k_iter != VEC_MMA_K_ITER:
                problems.append(f"k_iter {c.k_iter}, not {VEC_MMA_K_ITER}")
        elif family == "vhmma":
            # Volta's HMMA kernel: one K loop of mma.m8n8k4 over a 256-value superblock of the
            # warp's eight rows; k_iter its m16n8-equivalent work, 8 rows x 8 NG tokens x 256 / 128
            # per set (SwiGLU: two sets in the one loop).
            sets = 2 if int(k[1]) == 2 else 1
            want = 128 * int(k[2]) * sets
            if c.loops != 1:
                problems.append(f"{c.loops} candidate loops")
            if c.mma == 0:
                problems.append("no MMA in the loop")
            if c.k_iter != want:
                problems.append(f"k_iter {c.k_iter}, not {want}")
        elif family in ("vgemv", "vgemvr"):
            # Volta's GEMV: FFMA, no MMA (k_iter 0); one K loop a set (SwiGLU: the gate's, then the
            # up's, kSets loops; the heavier is counted, so a superblock costs `loops` iterations).
            sets = 2 if int(k[1]) == 2 else 1
            if c.loops != sets:
                problems.append(f"{c.loops} candidate loops, not {sets}")
            if c.mma != 0:
                problems.append(f"{c.mma} MMAs in the iteration")
        problems += c.schedule_problems()
        if problems:
            out.append(f"{family} {row_key(k)}: {'; '.join(problems)}")
    if family == "r8":
        # One codec's loop covers the same K an iteration in every schedule, epilogue and token
        # width (its group and ring are the codec's and the architecture's, not the schedule's).
        per_codec = {}
        for k, v in rows.items():
            if v[4] is not None and v[4].k_iter > 0:
                per_codec.setdefault(k[0], set()).add(v[4].k_iter)
        for codec, values in sorted(per_codec.items()):
            if len(values) != 1:
                out.append(f"r8 {codec}: k_iter differs between its rows: {sorted(values)}")
    return out


def source_hash(root):
    """sha256 over the device sources (SOURCE_DIRS, SOURCE_GLOBS), path and text, sorted."""
    h = hashlib.sha256()
    for d in SOURCE_DIRS:
        base = os.path.join(root, d)
        paths = []
        for dirpath, _, files in os.walk(base):
            for f in files:
                if f.endswith(SOURCE_GLOBS):
                    paths.append(os.path.join(dirpath, f))
        for p in sorted(paths):
            h.update(os.path.relpath(p, root).replace(os.sep, "/").encode())
            h.update(b"\0")
            with open(p, "rb") as f:
                h.update(f.read().replace(b"\r\n", b"\n"))
            h.update(b"\0")
    return h.hexdigest()


def row_key(key):
    return " ".join(str(v) for v in key)


def row_line(key, value):
    fields = [FAMILY, *key, *value[:4]]
    if value[4] is not None:
        fields += value[4].row()
    return " ".join(str(v) for v in fields)


def render(arch, rows, nvcc, flags, source):
    """The snapshot's text: schema 4 where every row carries its loop and schedule; the resources
    alone where there is no loop. A row with a loop but no schedule is an error."""
    loops = [v[4] for v in rows.values() if v[4] is not None]
    if not loops:
        schema = 1
    elif all(c.scheduled and c.streamed for c in loops):
        schema = SCHEMA
    elif all(c.scheduled and not c.streamed for c in loops):
        schema = 4  # rows kept from a schema 4 file by an --update of another family
    else:
        fail("a row has no control codes, or rows of schema 4 and 5 mix: only a loop with its "
             "schedule (and, in schema 5, its weight loads in flight) is written")
    columns = SCHEMA_COLUMNS[schema][0]
    lines = [
        f"# NInferno kernel facts, schema {schema}: what ptxas made of the register-MMA kernels of",
        f"# the sm_{arch} build, read off the linked binary with cuobjdump. Per kernel: the registers",
        "# a thread keeps, its stack frame and local bytes, the CTA's static shared memory",
        "# (--dump-resource-usage); then the K loop's instructions per iteration (-sass; one",
        "# iteration is two K steps, k_iter K values per warp): the candidate loops found, the",
        "# MMAs, of them the min-term ones (A = 1.0 pairs) and the MMA shape, the loads and stores",
        "# by space with the bytes a warp requests (32 lanes x width; LDG global, LD generic, LDGSTS",
        "# async copy, LDS/STS shared, LDL/STL local), SHFL, integer and float ALU, uniform-datapath,",
        "# the rest, the total; then the static schedule from the control codes ptxas wrote: the",
        "# stall counts summed over the iteration (the clocks one warp alone takes to issue it), its",
        "# instructions that wait on a scoreboard and of them those waiting on a local load, and the",
        "# code outside the K loop (the instructions the entry reaches beyond the loop, their stall",
        "# sum, scoreboard waits and CTA barriers). Static counts of one full iteration; how the",
        "# loop is found and the control code read is in tools/kernel_facts/sass_counts.py.",
    ] + ([
        "# Schema 5 adds the weight loads (the streamed LDG .EF) of the iteration walked twice: the",
        "# most a lane keeps in flight and their bytes (wldg_peak, wldg_peak_bytes; #1196), the",
        "# waits that expose a global load, one a generation (wglb_waits), and the stall clocks",
        "# from each such generation's first load to its wait, summed (wglb_gap; #1291).",
    ] if schema == 5 else []) + [
        "# Generated by tools/kernel_facts/kernel_facts.py; never edited by hand. The selector's",
        "# price reads this file, not the host GPU's kernels (ops/generic/kernel_facts.h, #612), and",
        "# ninferno_kernel_facts_test asserts that a build's kernels equal it. After a kernel or",
        "# toolchain change regenerate it with the build's own binary:",
        f"#   python3 tools/kernel_facts/kernel_facts.py extract --binary <linked exe> --arch {arch}",
        f"#     --nvcc <version> -o src/ops/generic/data/kernel_facts/sm_{arch}.txt",
        f"arch {arch}",
        f"nvcc {nvcc}",
        f"flags {flags}",
        f"source {source}",
        f"kernels {len(rows)}",
        f"columns {' '.join(columns)}",
    ]
    lines += [row_line(k, rows[k]) for k in sorted(rows)]
    return "\n".join(lines) + "\n"


# What each section family's comment says it holds (render_section).
SECTION_NOTES = {
    "mmq": (
        "# ggml's matrix kernel, mul_mat_q<type, J, fallback, prec> (third_party/ggml-quants",
        "# mmq.cuh, built by src/ops/generic/ggml_mmq; key: the ggml_type and ggml_prec values, the",
        "# column tile J, the fallback flag). One iteration of the counted loop is one unit: a",
        "# 128-row x J-column tile over 256 K values (the unit core/generation.h MmqLaunchLaw prices);",
        "# the stream-k body holds it twice (with and without the fixup write), the heavier is",
        "# counted. The 80- and 96-column kernels are empty (loops 0) where the generation does not",
        "# take them.",
    ),
    "w4a8": (
        "# The W4A8 tiles (src/ops/generic/generic_w4a8.cuh): w4a8_kernel<codec, schedule, epilogue,",
        "# flavor> (stages and producers 0) and the producer-warp tile w4a8_ws_kernel<codec,",
        "# schedule, epilogue, stages, producers> (flavor 0; its MMA warps' loop is the counted",
        "# loop). One iteration is one 128-value K tile. After the wait classes, the producer",
        "# warps' loop (prod_, #613 PR-6): the BAR loop without an MMA, one iteration a K tile;",
        "# loops 0 on the classic tile.",
    ),
    "gemma4": (
        "# The Gemma 4 attention kernels (src/ops/softmax_attention/gemma4, #830):",
        "# gemma4_attention_kernel<Gemma4Geometry<D, G, slice>, WR, Bc, Partial, Fp8, Chain> (kernel",
        "# `attention`, rows = WR) and the Volta decode kernels gemma4_volta_decode_kernel<D, MaxRows>",
        "# and gemma4_volta_decode_tiled_kernel<D, MaxRows> (`volta`, `volta_tiled`, rows = MaxRows,",
        "# the other columns 0). Resources alone: the decode plan reads the CTAs an SM holds",
        "# (core/kernel_occupancy.h), never the host's kernels.",
    ),
    "r8": (
        "# The R8 decode kernels (src/ops/generic/generic_r8.cuh, #613 PR-10): r8_kernel<codec,",
        "# R8Schedule<warps, rows>, NT, epilogue, kPre> (pre 1: the activation arrives quantized;",
        "# otherwise each CTA quantizes the [NT, K] activation into shared memory first). No",
        "# tensor-core MMA: the counted loop is the one holding the dp4a (IDP), one iteration a",
        "# group of 32-value blocks per lane and row; k_iter the K values one iteration covers per",
        "# row and token (128 per dp4a over rows x sets x token slots), the MMA columns 0. After the",
        "# pipe counts, the pro_ columns: the activation quantizer's loop (marked by F2I; pro_loops",
        "# 0 where pre is 1), one iteration's instructions, integer and float work, global bytes",
        "# loaded and shared bytes stored per warp, and its stall sum. Then the waits that expose a",
        "# global load's latency (a wait on a scoreboard with an LDG pending): glb_waits in one",
        "# dp4a iteration, outside_glb_waits outside both loops, pro_glb_waits in one quantizer",
        "# iteration.",
    ),
    "i8": (
        "# The I8 tiles (src/ops/generic/generic_i8.cu, #613 PR-6): i8_kernel<WT, WN, Stages, Bits,",
        "# epilogue> (I8Tile: a CTA of WT x WN warps over 64 WT tokens x 64 WN weight rows, the",
        "# weight codes as the int8 MMA's unsigned operand, the activation quantized by",
        "# i8_quantize_kernel first). Compiled from sm_80 on (NINFERNO_I8_KERNELS); below, empty",
        "# bodies (loops 0). One iteration of the counted loop is one cp.async stage: one group of",
        "# 64 K values.",
    ),
    "moer8": (
        "# The routed-expert R8 kernels (src/ops/moe/moe_r8.cuh, #619 step 11): moe_r8_kernel<codec,",
        "# R8Schedule<warps, rows>, NT, stage, kPre>, stage as moe_internal.h's Stage (0 Router,",
        "# 1 GateUp, 2 Down, 3 Up). Counted as the r8 rows: the dp4a loop (IDP), the pro_ columns",
        "# the activation quantizer's loop (F2I), the global-load waits after them.",
    ),
    "moegemm": (
        "# The routed-expert register-MMA kernels (src/ops/moe/moe_gemm.cuh, #619 step 11):",
        "# moe_gemm_kernel<decoder, RmmaSchedule<warps_m, warps_k, m_tiles, n_tiles, cluster>,",
        "# stage>; k_iter as the rmma rows' (m16n8 tiles a warp, twice in the GateUp stage).",
    ),
    "vec": (
        "# ggml's vector kernels (src/ops/generic/ggml_mmq/ggml_vec.cu, #763): vec_kernel<type, T,",
        "# KS, Gated, Bounded>, keyed as the ggml_type value, the tokens, the static K the slice loop",
        "# unrolls over (0: the runtime K) and the two flags. The launch reads the CTAs an SM holds",
        "# (core/kernel_occupancy.h) and a bounded twin's local bytes, never the host's kernels; the",
        "# analyzer (tools/route_pick) reads the K loop's counts, the loop marked by its dp4a (IDP).",
        "# A warp takes a row pair (the gated kernel: one row's two sets) and all T tokens: 2 x T",
        "# products, so k_iter is 1024 for the runtime-K loop (a slice of 32 values a lane) and KS",
        "# for the unrolled ones (the whole K in one trip of the row loop). Q2_K (10) and IQ1_M",
        "# (29) also take dp4a for the activation's block sums, so theirs is above it (1536,",
        "# 7680, 26112: 1.5x; up to 1.6x in some instances; 0 where their dp4a count does not",
        "# divide by 2 x T).",
        "# A row whose loop columns are all 0 (no loop, nothing outside it) would be unknown flow:",
        "# an indirect branch the counter cannot follow (a compiled switch, which the gated store",
        "# by selects removed on sm_100 / sm_120a, #1179); its resources would hold, its counts be",
        "# unknown, not zero. No committed row is.",
        "# After the pipe counts, the iteration's waits on a global and on a shared load, then the",
        "# global loads the K loop keeps in flight a lane at most and the bytes they hold (ldg_peak,",
        "# ldg_peak_bytes; sass_counts.py peak_loads_in_flight, #1185): with the CTAs the registers",
        "# let an SM hold, the bytes an SM keeps in flight.",
    ),
    "vecmma": (
        "# The vector family's few-row int8 MMA tiles (ggml_vec.cu, #1162; route ggml_vec.mma):",
        "# vec_mma_kernel<type, Gated>, keyed as the ggml_type value and the flag. A CTA of four",
        "# warps over 16 rows (the gated kernel: 8 rows' two sets) and up to 8 tokens; a warp takes",
        "# every fourth 256-value super-block, one m16n8 tile: eight k32 MMAs (Q4_K, Q5_K) or",
        "# sixteen k16 (Q6_K) an iteration, k_iter 256. Below sm_80 the MMA is a trap stand-in",
        "# (the route needs sm_80, route_requires): those rows have no MMA in their loop.",
    ),
    "vhmma": (
        "# Volta's HMMA kernel of the decode and verify widths (src/ops/generic/generic_volta_hmma.cu,",
        "# #1165), sm_70 alone: volta_hmma_kernel<format, epilogue, NG, ahead>, the kernel run_route",
        "# takes for an rmma.* route of its formats there (volta_hmma_takes); NG the 8-token column",
        "# groups, ahead the superblocks it loads ahead. A warp holds eight weight rows; one iteration",
        "# of the counted loop is one 256-value superblock of them, both sets of a SwiGLU call in it;",
        "# k_iter its m16n8-equivalent MMA work, 128 x NG x sets.",
    ),
    "vgemv": (
        "# Volta's decode GEMV (src/ops/generic/generic_volta_gemv.cu, #1165), sm_70 alone:",
        "# volta_kquant_gemv_kernel<format, epilogue, NT>, a warp per output row over NT tokens, the",
        "# codes decoded to FP32 against FP32 activations (FFMA, no MMA); run_route takes it for a",
        "# lane-local register-MMA call the HMMA kernel does not (volta_gemv_takes). One iteration of",
        "# the counted loop is one 256-value superblock of the row; no MMA, so k_iter 0. A SwiGLU call",
        "# (E 2) runs two K loops, the gate's then the up's (kSets): loops 2, the heavier counted, so a",
        "# superblock costs two iterations. Compiled on every arch, routed on sm_70 alone.",
    ),
    "vgemvr": (
        "# The same GEMV over R output rows a warp, for a large store (volta_kquant_gemv_rows_kernel<",
        "# format, epilogue, NT, R>, generic_volta_gemv.cu), sm_70 alone. One iteration of the counted",
        "# loop is one 256-value superblock of the warp's rows; k_iter 0 and the SwiGLU loops as vgemv.",
        "# launch_format takes R > 1 for a store alone: the other epilogues' rows are compiled, never",
        "# launched.",
    ),
}


def render_section(family, rows, nvcc):
    """The text of one section family's rows (#785), appended after the register-MMA rows: a
    `family <name>` line, its own nvcc, kernel count and columns (family_nvcc, family_kernels,
    family_columns: so the file's own nvcc, kernels and columns lines stay the register-MMA ones
    every reader and script takes), the rows. The loop columns are schema 4's and the pipe counts
    (sass_counts.SECTION_FIELDS), or the resources alone where no row has a loop."""
    f = FAMILIES[family]
    loops = [v[4] for v in rows.values() if v[4] is not None]
    if loops and not all(c.scheduled for c in loops):
        fail(f"a {family} row has no control codes: only the loop and its schedule are written")
    columns = f.schema_columns()[4 if loops else 1][0]
    loop_notes = (
        "# The columns: the key, the resources, the loop's counts and schedule as above, then the",
        "# pipe counts of the same iteration: I2F, I2FP, FFMA, FMUL, FADD, IMAD, BAR (sass_counts.py).",
        "# k_iter is the warp's MMA work per iteration over one m16n8 tile (m x n x k / 128)."
        if f.marker != "IDP" else
        "# k_iter is the K values one iteration covers per product (128 per dp4a over the row x token"
        "\n# products a warp accumulates; sass_counts.py), the MMA columns 0.",
    ) if f.loop else ("# The columns: the key, then the resources as above.",)
    lines = [
        f"family {family}",
        *SECTION_NOTES[family],
        *loop_notes,
        f"family_nvcc {nvcc}",
        f"family_kernels {len(rows)}",
        f"family_columns {' '.join(columns)}",
    ]
    lines += [" ".join(str(v) for v in [family, *k, *rows[k][:4]] +
                       (rows[k][4].row() if rows[k][4] is not None else [])) for k in sorted(rows)]
    return "\n".join(lines) + "\n"


def split_sections(text):
    """(the register-MMA part, {family: its section's text}) of a snapshot's text: each section
    runs from its `family` line to the next one or the end."""
    lines = text.splitlines(keepends=True)
    starts = [i for i, l in enumerate(lines) if l.startswith("family ")]
    top = "".join(lines[:starts[0]] if starts else lines)
    sections = {}
    for n, s in enumerate(starts):
        name = lines[s].split()[1] if len(lines[s].split()) > 1 else ""
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        if name not in SECTION_FAMILIES or name in sections:
            fail(f"unexpected or repeated section: {lines[s].strip()}")
        sections[name] = "".join(lines[s:end])
    return top, sections


def parse_rows(family, lines, columns, what):
    """{key: (registers, stack, local, shared, LoopCounts or None)} of one family's row lines
    under its columns line; fails on any other columns, a row of another width, a malformed field
    or a schedule no kernel has (LoopCounts.schedule_problems)."""
    f = FAMILIES[family]
    columns = tuple(columns.split())
    schemas = f.schema_columns() if family != FAMILY else SCHEMA_COLUMNS
    known = [s for s, (c, _) in schemas.items() if c == columns]
    if not known:
        fail(f"unexpected {what}: {' '.join(columns)}")
    width = len(columns)
    keys = len(f.key_columns)
    head = len(f.row_head)
    loop_width = schemas[known[0]][1]
    rows = {}
    for line in lines:
        fields = line.split()
        if len(fields) != width:
            fail(f"a row of {len(fields)} fields under {width} columns: {line}")
        try:
            key = f.parse_key(fields[1:1 + keys])
            loop = fields[head:head + loop_width]
            counts = sass_counts.LoopCounts.from_row(loop) if loop_width else None
            if counts is not None and (counts.pipes != f.pipes or counts.waits != f.waits):
                raise ValueError("pipe columns of another family")
            rows[key] = (*(int(v) for v in fields[1 + keys:head]), counts)
        except ValueError as error:
            fail(f"malformed row ({error}): {line}")
        if counts is not None and counts.schedule_problems():
            fail(f"a schedule no kernel has ({'; '.join(counts.schedule_problems())}): {line}")
    return rows


def parse_sections(text):
    """(header, {family: {"nvcc", "kernels", "rows"}}) of a snapshot: the register-MMA part (the
    file's header lines and `rmma` rows, schema 4 or the resources-only schema 1) under FAMILY,
    then every section (render_section). Any other columns line fails: regenerate the file."""
    top, section_texts = split_sections(text)
    header, rmma_lines = {}, []
    for line in top.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if fields[0] == FAMILY:
            rmma_lines.append(line)
        else:
            header[fields[0]] = line[len(fields[0]) + 1:] if len(fields) > 1 else ""
    for want in ("arch", "nvcc", "kernels", "columns"):
        if want not in header:
            fail(f"snapshot has no '{want}' line")
    # Every row spells the header's columns, those of one schema, never a mixture.
    rows = parse_rows(FAMILY, rmma_lines, header["columns"], "columns")
    if int(header["kernels"]) != len(rows):
        fail(f"snapshot says {header['kernels']} kernels, holds {len(rows)}")
    sections = {FAMILY: {"nvcc": header["nvcc"], "kernels": len(rows), "rows": rows}}
    for family, section in section_texts.items():
        sections[family] = parse_section(family, section)
    return header, sections


def parse_section(family, section):
    """{"nvcc", "kernels", "rows"} of one section family's text (split_sections)."""
    own, row_lines = {}, []
    for line in section.splitlines()[1:]:
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if fields[0] == family:
            row_lines.append(line)
        elif fields[0] in ("family_nvcc", "family_kernels", "family_columns"):
            own[fields[0]] = line[len(fields[0]) + 1:] if len(fields) > 1 else ""
        else:
            fail(f"unexpected line in the {family} section: {line}")
    for want in ("family_nvcc", "family_kernels", "family_columns"):
        if want not in own:
            fail(f"the {family} section has no '{want}' line")
    family_rows = parse_rows(family, row_lines, own["family_columns"], "family_columns")
    if int(own["family_kernels"]) != len(family_rows):
        fail(f"the {family} section says {own['family_kernels']} kernels, holds "
             f"{len(family_rows)}")
    return {"nvcc": own["family_nvcc"], "kernels": len(family_rows), "rows": family_rows}


def parse_snapshot(text):
    """(header, {key: (registers, stack, local, shared, LoopCounts or None)}) of a snapshot's
    register-MMA kernels, schema 5, or a schema 1 file (resources only), which parses with None
    for the loop; its sections (parse_sections) are parsed and checked too. Any other columns
    line fails: regenerate the file. A schedule no kernel can have
    (LoopCounts.schedule_problems) fails."""
    header, sections = parse_sections(text)
    return header, sections[FAMILY]["rows"]


def image_arch(rows, arch):
    """The binary's image for the arch label: sm_<label>; a family target's image is sm_120f."""
    name = "sm_" + arch
    if name in rows:
        return name
    fail(f"the binary holds no sm_{arch} image, only {', '.join(sorted(rows)) or 'none'}")


def family_list(text):
    """The --families argument: FAMILIES names, comma-separated, in the snapshot's order."""
    names = [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if n not in FAMILIES]
    if unknown or not names:
        fail(f"unknown families {', '.join(unknown) or '(none)'}: {', '.join(FAMILIES)}")
    return tuple(f for f in FAMILIES if f in names)


# (arch, family) pairs extracted with their resources alone (#762). ggml's matrix kernel runs from
# sm_75 on (route_requires GgmlMmq, mmq_admits): its sm_70 instances are compiled and never
# launched, so no price reads their loop, and the loop audit cannot place it (no barrier in any
# candidate iteration). Their section's columns stop at the resources, as a schema 1 file's.
RESOURCES_ONLY = {("70", "mmq")}


def cmd_extract(args):
    # A family of other archs only (Family.archs) is not part of this arch's snapshot.
    families = tuple(f for f in family_list(args.families)
                     if FAMILIES[f].archs is None or str(args.arch) in FAMILIES[f].archs)
    sass = () if args.no_sass else tuple(
        f for f in families if FAMILIES[f].loop and (args.arch, f) not in RESOURCES_ONLY)
    extracted = extract_families(args.binary, args.cuda_bin, args.arch, args.dump, args.sass_dump,
                                 families, sass, args.sass_batch)
    if FAMILY in families and not extracted[FAMILY]:
        fail("no rmma_kernel in the binary")
    for f in families:
        if f != FAMILY and not extracted[f]:
            print(f"kernel_facts: no {f} kernel in the binary: no {f} section", file=sys.stderr)
    families = tuple(f for f in families if f == FAMILY or extracted[f])
    audit = loop_audit(extracted[FAMILY]) if FAMILY in families else []
    for f in families:
        if f != FAMILY:
            audit += family_audit(f, extracted[f], args.arch)
    for line in audit:
        print(f"kernel_facts: {line}", file=sys.stderr)
    nvcc = args.nvcc or "unknown"
    # --update: the families extracted replace their part of the file, the rest is kept byte for
    # byte (a section family added to a snapshot leaves its register-MMA rows as they were).
    top, sections = "", {}
    if args.update:
        with open(args.update) as f:
            old = f.read()
        top, sections = split_sections(old)
        # What is kept must parse; a family replaced may be in an earlier column layout.
        parse_sections(top + "".join(sections[f] for f in SECTION_FAMILIES
                                     if f in sections and f not in families))
    if FAMILY in families:
        source = args.source or (source_hash(args.source_root) if args.source_root else "unknown")
        top = render(args.arch, extracted[FAMILY], nvcc, args.flags or "unknown", source)
    elif not args.update:
        fail("without the rmma family, extract writes into a snapshot: pass --update FILE")
    for f in families:
        if f != FAMILY:
            rows = extracted[f]
            if f in REGISTER_ALLOCATIONS and f in sections:
                rows = keep_allocations(f, args.arch, section_rows_to_keep(f, sections[f]), rows)
            sections[f] = render_section(f, rows, nvcc)
    text = top + "".join(sections[f] for f in SECTION_FAMILIES if f in sections)
    if args.update:
        header, _ = parse_sections(text)
        if header["arch"] != args.arch:
            fail(f"{args.update} is the snapshot of sm_{header['arch']}, not sm_{args.arch}")
    output = args.output or args.update
    counts = ", ".join(f"{len(extracted[f])} {f}" for f in families)
    if output:
        with open(output, "w", newline="\n") as f:
            f.write(text)
        print(f"kernel_facts: wrote {counts} kernels of sm_{args.arch} to {output}")
    else:
        sys.stdout.write(text)
    if audit:
        # Written for inspection, but not a snapshot to commit: the loop finder did not settle.
        print(f"kernel_facts: {len(audit)} loop audit findings (above): the counts are not "
              "settled, do not commit them", file=sys.stderr)
        return 1
    return 0


def elf_section(path, name):
    """The bytes of an ELF64 file's section `name`, or None (not ELF64, or no such section)."""
    found = elf_sections(path, lambda n: n == name.encode())
    return found[0][1] if found else None


def device_code(path):
    """Every fatbin section of an ELF64 binary, name and bytes in file order: .nv_fatbin (the
    linked image) and, under separable compilation, any __nv_relfatbin the objects left; not
    .nvFatBinSegment, which holds the images' addresses. A Windows PE engine names them in eight
    characters (.nv_fatb, __nv_rel; .nvFatBi holds the addresses). None when there is none."""
    found = elf_sections(path, lambda n: b"fatbin" in n.lower() and n != b".nvFatBinSegment")
    if not found:
        found = pe_sections(path, lambda n: n in (b".nv_fatb", b"__nv_rel"))
    return b"".join(n + b"\0" + d for n, d in found) if found else None


def pe_sections(path, wanted):
    """[(name, bytes)] of a PE file's sections whose (eight-character) name `wanted` takes, in
    file order, each its virtual size of bytes (the raw size pads it to the file alignment); []
    when the file is not PE."""
    out = []
    with open(path, "rb") as f:
        dos = f.read(64)
        if len(dos) < 64 or dos[:2] != b"MZ":
            return out
        pe, = struct.unpack_from("<I", dos, 0x3C)
        f.seek(pe)
        head = f.read(24)
        if len(head) < 24 or head[:4] != b"PE\0\0":
            return out
        count, = struct.unpack_from("<H", head, 6)
        optional, = struct.unpack_from("<H", head, 20)
        f.seek(pe + 24 + optional)
        table = f.read(40 * count)
        if len(table) < 40 * count:
            return []
        for i in range(count):
            name, vsize, _, rsize, rptr = struct.unpack_from("<8sIIII", table, 40 * i)
            name = name.rstrip(b"\0")
            if wanted(name):
                f.seek(rptr)
                out.append((name, f.read(min(vsize, rsize) if vsize else rsize)))
    return out


def elf_sections(path, wanted):
    """[(name, bytes)] of an ELF64 file's sections whose name `wanted` takes, in file order; []
    when the file is not little-endian ELF64."""
    out = []
    with open(path, "rb") as f:
        head = f.read(64)
        if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
            return out
        shoff, = struct.unpack_from("<Q", head, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", head, 0x3A)
        if shentsize < 64 or shnum == 0 or shstrndx >= shnum:
            return out

        def header(i):
            f.seek(shoff + i * shentsize)
            raw = f.read(64)
            if len(raw) < 64:
                return None
            sh_name, _, _, _, offset, size = struct.unpack_from("<IIQQQQ", raw)
            return sh_name, offset, size

        names = header(shstrndx)
        if names is None:
            return out
        f.seek(names[1])
        table = f.read(names[2])
        for i in range(shnum):
            h = header(i)
            if h is None:
                return []
            end = table.find(b"\0", h[0])
            if end >= 0 and wanted(table[h[0]:end]):
                f.seek(h[1])
                out.append((table[h[0]:end], f.read(h[2])))
    return out


def check_key(args):
    """What a passed check rests on: the binary's device code (its fatbin sections, device_code:
    the part cuobjdump reads, which stripping the binary or setting its run path leaves as it
    was; the whole file where there is none) or the saved dumps, the snapshot, the nvcc named, the options
    and this checker's own source. A stamp holding it says the check passed on exactly these.
    None when an input is missing (the check then says what is)."""
    h = hashlib.sha256()
    try:
        for path in (args.binary, args.dump, args.sass_dump, args.expected, __file__,
                     sass_counts.__file__):
            h.update(b"\0" + str(bool(path)).encode())
            if not path:
                continue
            device = device_code(path) if path == args.binary else None
            if device is not None:
                h.update(b"device code\0" + device)
                continue
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
    except OSError:
        return None
    h.update(repr((args.nvcc, args.no_sass, args.cuda_bin, args.sass_batch)).encode())
    return h.hexdigest()


def cmd_check(args):
    # --stamp: a resumed release run re-checks every engine it already packed (minutes each);
    # one checked before on exactly these inputs passes again without the SASS pass.
    key = check_key(args) if args.stamp else None
    if key:
        try:
            with open(args.stamp) as f:
                if f.read().strip() == key:
                    print(f"kernel_facts: {args.binary or args.dump} unchanged since it equalled "
                          f"{args.expected} ({args.stamp})")
                    return 0
        except OSError:
            pass
    status = check_once(args)
    if key and status == 0:
        os.makedirs(os.path.dirname(os.path.abspath(args.stamp)), exist_ok=True)
        with open(args.stamp, "w") as f:
            f.write(key + "\n")
    return status


def check_once(args):
    if not os.path.exists(args.expected):
        print(f"kernel_facts: no snapshot {args.expected} for this build architecture: generate "
              "it with\n  python3 tools/kernel_facts/kernel_facts.py extract --binary "
              f"{args.binary or args.dump} --arch <label> --nvcc {args.nvcc or '<version>'} "
              f"-o {args.expected}")
        return 1
    with open(args.expected) as f:
        header, sections = parse_sections(f.read())
    arch = header["arch"]
    # Per family (the register-MMA rows, then each section the snapshot has): a section without
    # loop columns is checked on its resources alone; under another nvcc than the one it records
    # the kernel set is all that is compared, so the SASS pass (minutes) is not run for it.
    families = tuple(f for f in FAMILIES if f in sections)
    other = {f: bool(args.nvcc) and args.nvcc != sections[f]["nvcc"] for f in families}
    with_sass = tuple(f for f in families if not args.no_sass and not other[f] and
                      any(v[4] is not None for v in sections[f]["rows"].values()))
    # The families the snapshot has no section for are read for their count alone.
    absent = tuple(f for f in FAMILIES if f not in sections)
    extracted = extract_families(args.binary, args.cuda_bin, arch, args.dump, args.sass_dump,
                                 families + absent, with_sass, args.sass_batch)
    for f in absent:
        if extracted[f]:
            print(f"kernel_facts: {args.expected} has no {f} section: the build's "
                  f"{len(extracted[f])} {f} kernels are not checked")
    status = 0
    for f in families[1:]:
        status = max(status, check_section(args, f, sections[f], extracted[f], other[f],
                                           f in with_sass, arch))
    expected = sections[FAMILY]["rows"]
    got = extracted[FAMILY]
    with_sass = FAMILY in with_sass
    other_nvcc = other[FAMILY]
    if not with_sass:
        expected = {k: (*v[:4], None) for k, v in expected.items()}
    missing = sorted(k for k in expected if k not in got)
    extra = sorted(k for k in got if k not in expected)
    rmma = compare_rmma(args, header, arch, expected, got, missing, extra, other_nvcc,
                        with_sass)
    if status or rmma == 1:
        return 1
    skipped = [f for f in families if other[f]]
    if skipped:
        # #1509: compared by the kernel set alone is not checked; ctest shows only "Skipped", so
        # the last line says what was not compared, in one form a gate greps.
        for line in not_checked_lines(args.nvcc, arch, sections, families, skipped):
            print(line)
        return 77
    return rmma


# The line a check prints when it compared a family's kernel set alone (#1509); a gate reading the
# ctest log (tools/audit/ctest_skips.sh) counts every such line as a check not run.
NOT_CHECKED_MARK = "KERNEL FACTS NOT CHECKED"


def not_checked_lines(nvcc, arch, sections, families, skipped):
    """One NOT_CHECKED_MARK line per snapshot nvcc among the skipped families; the families are
    named unless every one of the snapshot's was skipped."""
    by_nvcc = collections.defaultdict(list)
    for f in skipped:
        by_nvcc[sections[f]["nvcc"]].append(f)
    lines = []
    for theirs, names in sorted(by_nvcc.items()):
        which = "" if len(skipped) == len(families) else f", sections {', '.join(names)}"
        lines.append(f"{NOT_CHECKED_MARK}: build nvcc {nvcc}, snapshot nvcc {theirs} "
                     f"(sm_{arch}{which}): resources not compared")
    return lines


def compare_rmma(args, header, arch, expected, got, missing, extra, other_nvcc, with_sass):
    """check's verdict on the register-MMA rows: 0 equal, 77 another nvcc with the same kernels,
    1 different (the kernels listed)."""
    if other_nvcc and not (missing or extra):
        # The set of kernels does not depend on the compiler; their registers and schedules do.
        print(f"kernel_facts: SKIPPED the resources and loop counts: this build's nvcc "
              f"{args.nvcc} is not the snapshot's {header['nvcc']} ({args.expected}); ptxas then "
              "allocates other registers and schedules other instructions by construction. The "
              "kernel set agrees. The price reads the snapshot either way; regenerate it only on "
              "the release toolchain.")
        return 77
    differ = [] if other_nvcc else sorted(
        k for k in expected if k in got and expected[k] != got[k])
    if not (missing or extra or differ):
        print(f"kernel_facts: {len(got)} kernels of sm_{arch} equal {args.expected}"
              + ("" if with_sass else " (resources only)"))
        return 0
    list_differences(args, differ, missing, extra, expected, got, row_line)
    binary = args.binary or args.dump
    print(f"kernel_facts: the sm_{arch} kernels of {binary} differ from {args.expected}: "
          f"{len(differ)} changed, {len(missing)} missing, {len(extra)} new (nvcc "
          f"{args.nvcc or 'unknown'}, snapshot {header['nvcc']}). A kernel, flag or compiler "
          "change moved them: regenerate the snapshot with\n"
          f"  python3 tools/kernel_facts/kernel_facts.py extract --binary {binary} "
          f"--arch {arch} --nvcc <version> -o {args.expected}\n"
          "and review the selector goldens that move with it.")
    return 1


def list_differences(args, differ, missing, extra, expected, got, line):
    """The differing, missing and new rows, at most args.show of them."""
    shown = 0
    for k in differ:
        if shown < args.show:
            print(f"  {line(k, expected[k])}\n    build: {line(k, got[k])}")
        shown += 1
    for k in missing:
        if shown < args.show:
            print(f"  missing in the build: {line(k, expected[k])}")
        shown += 1
    for k in extra:
        if shown < args.show:
            print(f"  not in the snapshot: {line(k, got[k])}")
        shown += 1
    if shown > args.show:
        print(f"  ... {shown - args.show} more")


# Section rows whose SASS ptxas does not reproduce from the same source (#968): built twice clean
# from one tree (sm_89, nvcc 13.4.92, no ccache, the five R8 translation units), 2 of 2019
# functions came out with another schedule (3540 against 3556 SASS lines), and a third after a
# comment line elsewhere in a header they include, all pre-quantized nt = 8 instances; on sm_75
# and sm_86 other rows of the same kind moved between trees (sm_75: W4a8Ggml32<2> at both
# epilogues). check holds every pre-quantized nt = 8 R8 row to its resources (the registers,
# stack, local and shared bytes, which never moved) and reports its loop counts beside, never
# failing on them: the R8 law prices T = 1 only and reads no nt = 8 row (#966). extract still
# writes the build's counts, except on a row REGISTER_ALLOCATIONS also counts (sm_80
# W4a8U4ZpG<64> and <128> 4 2 8 1 1), whose section row it keeps (keep_allocations). `key` is the row's key fields (FAMILIES["r8"].key_columns:
# codec, warps, rows, nt, epilogue, pre).
def sass_unstable(family, key):
    return family == "r8" and int(key[3]) == 8 and int(key[5]) == 1


# Section rows whose registers ptxas does not reproduce from one source (#968). One translation
# unit, one path, no ccache, compiled 9 to 13 times with other compiles beside it, the two units
# below 41 times an arch (one alone, then ten rounds of four at once; tools as in #968's comments,
# nvcc 13.4.92; 13.5.37 the same): every moe and r8 unit gave one resource set except moe_gemm_q5.cu
# / moe_gemm_q6.cu, whose GroupwiseG64Decoder<5> / <6> kernels at RmmaSchedule<4, 1, 1, 1, 1>, the
# Down (2) and Up (3) stages, came out with the register counts below from the same PTX. Each arch's
# set is counted on that arch alone: its census and the rows its full builds wrote (sm_89 also the
# two trees of #968's ptx968 run). sm_75 and sm_120a gave one count in 41. Neither threads, cores,
# ASLR nor --allow-expensive-optimizations reproduce one allocation, and the loop counts move with
# the allocation. No price reads these rows: the MoE expert law prices the ggml K-quant decoders
# (tools/bench/moe_expert_law.py GEMM_DEC; a test keeps it so). check holds such a row to its stack,
# local and shared bytes and to a register count among the ones counted here, prints both counts and
# never fails on the loop counts, at another count or at the same one (extract --update keeps the
# section's row either way, so a re-extract does not flip it; after a source change to such a row,
# delete the row from the section first, then extract --update writes the build's): ptxas also
# makes two schedules at one count of these rows (sm_89 GroupwiseG64Decoder<5> 4 1 1 1 1 3 at 77 registers, outside the K
# loop 1086 / 734 total in an RTX 4090 serve build and an RTX 4070 Ti full build; sm_86 <6> 4 1 1 1 1 3
# at 72, 673 / 737 in two RTX 3060 full builds; nvcc 13.4.92, one source, #1226); extract --update keeps
# the section's row where the build's is another counted allocation (keep_allocations). A new count
# seen in a build is a new allocation of the same source: count it here (the census, #968) and rerun
# the check; no rebuild. Key: FAMILIES["moegemm"].key_columns (decoder, warps_m, warps_k, m_tiles,
# n_tiles, cluster, stage); per architecture label.
# r8 (key FAMILIES["r8"].key_columns: codec, warps, rows, nt, epilogue, pre): sm_80's
# W4a8U4ZpG<64> 4 2 8 1 1, a pre-quantized nt = 8 row (sass_unstable), with the stack, local and
# shared bytes equal throughout: 160 registers in full ninferno-serve builds on an RTX 3060 stand at
# master 5c10b6c8d (twice) and in a full build of 139136c74; 162, the committed count, in a
# kernel_facts_families.sh build of the r8 units (KFF_FAMILIES=r8) at 714a05ced on another stand's
# CPU; the r8 kernel files are unchanged between those trees, a few headers they include changed.
# Host, build kind and tree all differ between the two counts, so this is a counted pair, not a
# cause. Its <128> sibling, the same row shape and kernel source, the same pair: 162 (the
# committed count) in the 0.1.0-beta.2 release build of 5d510342f, 160 in that of 453492434 (the
# Qwen4 merge: no file under src/ops/generic changed), both ninferno-relbuild:24.04,
# nvcc 13.4.92, release flags, lgv100. No price reads the row (the R8 law prices T = 1 only, #966).
# mmq (key FAMILIES["mmq"].key_columns: type, J, fallback, prec): sm_70's mul_mat_q<2, 16, 0, 30>
# 95 / 96 and <2, 128, 0, 30> 172 / 177 registers, the stack, local and shared bytes equal, in clean
# (CCACHE_DISABLE=1) Quadro GV100 builds of one source with identical compile commands (the 19
# ggml_mmq units configured with tests on and off), nvcc 12.8.93: 95 / 172 at the 21.11 head, 96 /
# 177 in a full ctest build of b3f6d9c7c, 96 / 172 in ninferno-serve builds of both de7eebee5 and
# b3f6d9c7c (#1164). An allocation ptxas makes either way, not a commit; the counted MMQ unit is
# off (kMmqCountedUnit), so no price reads these rows.
REGISTER_ALLOCATIONS = {
    "moegemm": {
        "80": {
            ("GroupwiseG64Decoder<5>", 4, 1, 1, 1, 1, 2): (72, 77),
            ("GroupwiseG64Decoder<5>", 4, 1, 1, 1, 1, 3): (72, 77),
            ("GroupwiseG64Decoder<6>", 4, 1, 1, 1, 1, 2): (72, 77),
            ("GroupwiseG64Decoder<6>", 4, 1, 1, 1, 1, 3): (72, 78),
        },
        "86": {
            ("GroupwiseG64Decoder<5>", 4, 1, 1, 1, 1, 2): (72, 77),
            ("GroupwiseG64Decoder<5>", 4, 1, 1, 1, 1, 3): (72, 77),
            ("GroupwiseG64Decoder<6>", 4, 1, 1, 1, 1, 2): (72, 77),
            ("GroupwiseG64Decoder<6>", 4, 1, 1, 1, 1, 3): (72, 78),
        },
        "89": {
            ("GroupwiseG64Decoder<5>", 4, 1, 1, 1, 1, 2): (72, 77),
            ("GroupwiseG64Decoder<5>", 4, 1, 1, 1, 1, 3): (72, 77),
            ("GroupwiseG64Decoder<6>", 4, 1, 1, 1, 1, 2): (72, 77),
            ("GroupwiseG64Decoder<6>", 4, 1, 1, 1, 1, 3): (72, 78),
        },
        "90": {
            ("GroupwiseG64Decoder<5>", 4, 1, 1, 1, 1, 2): (72, 78),
            ("GroupwiseG64Decoder<5>", 4, 1, 1, 1, 1, 3): (72, 78),
            ("GroupwiseG64Decoder<6>", 4, 1, 1, 1, 1, 2): (72, 77),
            ("GroupwiseG64Decoder<6>", 4, 1, 1, 1, 1, 3): (72, 77),
        },
    },
    "r8": {
        "80": {
            ("W4a8U4ZpG<64>", 4, 2, 8, 1, 1): (160, 162),
            ("W4a8U4ZpG<128>", 4, 2, 8, 1, 1): (160, 162),
        },
    },
    "mmq": {
        "70": {
            (2, 16, 0, 30): (95, 96),
            (2, 128, 0, 30): (172, 177),
        },
    },
}


def keep_allocations(family, arch, old, new):
    """`new`, the rows of a build, with each row that differs from the section's (`old`) only by
    an allocation ptxas makes either way (register_unstable) taken from the section as it is: a
    re-extract does not flip such rows, nor the engine's embedded snapshot with them (#968)."""
    def keep(k, v):
        # Both rows carry their loop or neither (extract --no-sass writes the resources alone).
        return (k in old and (old[k][4] is None) == (v[4] is None) and
                register_unstable(family, arch, k, old[k], v))
    return {k: old[k] if keep(k, v) else v for k, v in new.items()}


def section_rows_to_keep(family, section):
    """The rows of a committed section that extract --update may keep (keep_allocations): its
    rows where its columns are today's, else none (a section in an earlier column layout is
    replaced whole, as before #968)."""
    columns = next((line.split()[1:] for line in section.splitlines()
                    if line.startswith("family_columns ")), None)
    today = [c for c, _ in FAMILIES[family].schema_columns().values()]
    if columns not in [list(c) for c in today]:
        return {}
    try:
        return parse_section(family, section)["rows"]
    except SystemExit:
        # A section that no longer parses (a stale kernel count, a schedule a newer rule refuses)
        # is replaced whole, as before #968: extract is its fix.
        print(f"kernel_facts: the committed {family} section does not parse: none of its rows "
              "kept", file=sys.stderr)
        return {}


def register_unstable(family, arch, key, expected, got):
    """Whether a row's build values differ from the section's only by an allocation ptxas makes
    either way (REGISTER_ALLOCATIONS): registers both among the counted ones, the other resources
    equal."""
    allowed = REGISTER_ALLOCATIONS.get(family, {}).get(arch, {}).get(tuple(key))
    # Both register counts among the counted ones, the other resources equal; the loop counts are
    # never held on these rows (they move with the schedule, at one count too).
    return (allowed is not None and expected[1:4] == got[1:4] and got[0] in allowed and
            expected[0] in allowed)


def section_line(family):
    """A section row's text, as render_section writes it."""
    return lambda k, v: " ".join(str(x) for x in [family, *k, *v[:4]] +
                                 (v[4].row() if v[4] is not None else []))


def check_section(args, family, section, got, other_nvcc, with_sass, arch):
    """check's verdict on one section family (#785): 0 where its kernels equal the section (their
    set alone under another nvcc than the section records, with a line saying so; check_once then
    exits 77), 1 where they
    differ (listed, with the command that regenerates the section)."""
    expected = section["rows"]
    if not with_sass:
        expected = {k: (*v[:4], None) for k, v in expected.items()}
        got = {k: (*v[:4], None) for k, v in got.items()}
    missing = sorted(k for k in expected if k not in got)
    extra = sorted(k for k in got if k not in expected)
    differ = [] if other_nvcc else sorted(
        k for k in expected if k in got and expected[k] != got[k])
    # #968: a row ptxas does not reproduce is held to its resources alone.
    unstable = [k for k in differ if sass_unstable(family, k) and expected[k][:4] == got[k][:4]]
    allocated = [k for k in differ if k not in unstable and
                 register_unstable(family, arch, k, expected[k], got[k])]
    differ = [k for k in differ if k not in unstable and k not in allocated]
    for k in unstable:
        print(f"kernel_facts: {family} {row_key(k)}: loop counts differ from the section, a row "
              f"ptxas does not reproduce (#968), resources equal: not a failure")
    for k in allocated:
        if got[k][0] == expected[k][0]:
            print(f"kernel_facts: {family} {row_key(k)}: loop counts differ from the section at "
                  f"{got[k][0]} registers, a schedule ptxas makes of this source at that count "
                  f"(#968, #1226, REGISTER_ALLOCATIONS): not a failure")
        else:
            print(f"kernel_facts: {family} {row_key(k)}: {got[k][0]} registers against the section's "
                  f"{expected[k][0]}, both allocations ptxas makes of this source (#968, "
                  f"REGISTER_ALLOCATIONS): not a failure")
    if not (missing or extra or differ):
        if other_nvcc:
            print(f"kernel_facts: {len(got)} {family} kernels of sm_{arch}: the set equals "
                  f"{args.expected}; SKIPPED their resources and loop counts (this build's nvcc "
                  f"{args.nvcc}, the section's {section['nvcc']})")
        else:
            print(f"kernel_facts: {len(got)} {family} kernels of sm_{arch} equal {args.expected}"
                  + ("" if with_sass else " (resources only)"))
        return 0
    list_differences(args, differ, missing, extra, expected, got, section_line(family))
    binary = args.binary or args.dump
    print(f"kernel_facts: the sm_{arch} {family} kernels of {binary} differ from "
          f"{args.expected}: {len(differ)} changed, {len(missing)} missing, {len(extra)} new "
          f"(nvcc {args.nvcc or 'unknown'}, section {section['nvcc']}). Regenerate the section "
          f"with\n  python3 tools/kernel_facts/kernel_facts.py extract --binary {binary} "
          f"--arch {arch} --nvcc <version> --families {family} --update {args.expected}")
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("extract", "check"):
        p = sub.add_parser(name)
        p.add_argument("--binary", help="the linked executable or shared library")
        p.add_argument("--dump", help="a saved `cuobjdump --dump-resource-usage` output instead")
        p.add_argument("--sass-dump", help="a saved `cuobjdump -sass` output of the image instead")
        p.add_argument("--no-sass", action="store_true",
                       help="resources only: no SASS pass, no loop columns")
        p.add_argument("--sass-batch", type=int, default=SASS_BATCH,
                       help="kernels per cuobjdump run of the SASS pass (0: the whole image at "
                            f"once; default {SASS_BATCH}, bounded memory)")
        p.add_argument("--cuda-bin", help="directory of cuobjdump and cu++filt")
        p.add_argument("--nvcc", help="the nvcc version the binary was built with")
    e = sub.choices["extract"]
    e.add_argument("--arch", required=True, help="the build architecture label (89, 120a, ...)")
    e.add_argument("--flags", help="the CUDA flags of the build, recorded in the header")
    e.add_argument("--source-root", help="the source tree, for the header's source hash")
    e.add_argument("--source", help="the source hash itself (from `hash`), in place of a tree")
    e.add_argument("--families", default=",".join(FAMILIES),
                   help=f"the kernel families to extract (default: all, {','.join(FAMILIES)})")
    e.add_argument("--update", help="a committed snapshot: the families extracted replace their "
                                    "part of it, the rest is kept byte for byte (written back "
                                    "unless -o names another file)")
    e.add_argument("-o", "--output")
    c = sub.choices["check"]
    c.add_argument("--expected", required=True, help="the committed snapshot")
    c.add_argument("--show", type=int, default=40, help="differing kernels to list")
    c.add_argument("--stamp", help="a file recording a passed check: a check on the same inputs "
                                   "passes again without extracting (written on a pass)")
    h = sub.add_parser("hash", help="print the source hash of a tree (the header's `source`)")
    h.add_argument("--source-root", required=True)
    args = parser.parse_args(argv)
    if args.command != "hash" and not (args.binary or args.dump):
        parser.error("--binary or --dump is required")
    if args.command != "hash" and not (args.binary or args.sass_dump or args.no_sass):
        parser.error("the SASS pass needs --binary or --sass-dump (or --no-sass)")
    if args.command == "hash":
        print(source_hash(args.source_root))
        return 0
    return cmd_extract(args) if args.command == "extract" else cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())
