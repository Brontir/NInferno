import io
import os
import re
import subprocess
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "audit"))
import golden_gate as gg

BLOCK_OPEN = ("if", "foreach", "while", "function", "macro", "block")


def cmake_commands(text):
    """[(lower-case command, argument text, nesting depth)] of a CMake file. Comments (`# ...` to
    the line end, `#[[ ... ]]` bracket comments) are dropped; a `#` or a parenthesis inside a quoted
    argument is text. The depth counts the if / foreach / while / function / macro / block
    commands open around a command (an if(...) itself is at the depth outside it)."""
    out, depth, i, n = [], 0, 0, len(text)
    while i < n:
        c = text[i]
        if c == "#":
            m = re.compile(r"#\[(=*)\[").match(text, i)
            if m:
                end = text.find("]" + m.group(1) + "]", m.end())
                i = n if end < 0 else end + len(m.group(1)) + 2
            else:
                end = text.find("\n", i)
                i = n if end < 0 else end
            continue
        m = re.compile(r"[A-Za-z_][A-Za-z0-9_]*[ \t]*\(").match(text, i)
        if not m:
            i += 1
            continue
        name = m.group(0).rstrip("( \t").lower()
        j, level, buf = m.end(), 1, []
        while j < n and level:
            d = text[j]
            if d == '"':
                k = j + 1
                while k < n and text[k] != '"':
                    k += 2 if text[k] == "\\" else 1
                buf.append(text[j:k + 1])
                j = k + 1
                continue
            if d == "#":
                end = text.find("\n", j)
                j = n if end < 0 else end
                continue
            level += (d == "(") - (d == ")")
            if level:
                buf.append(d)
            j += 1
        args = " ".join("".join(buf).split())
        if name.startswith("end") and name[3:] in BLOCK_OPEN:
            depth = max(depth - 1, 0)
        out.append((name, args, depth))
        if name in BLOCK_OPEN:
            depth += 1
        i = j
    return out


def reaches_at_top_level(text, command, arg_start):
    """True when the file has `command(<arg_start>...)` outside every block and not commented out,
    reached: no return() stands before it at any depth (conservative: a return() inside an if, a
    loop, a block, or a macro / function that is called, would end the file or skip the link in some
    configuration). An include must name the path exactly; other commands match by prefix."""
    for name, args, depth in cmake_commands(text):
        if name == "return":
            return False
        if name == command and depth == 0:
            first = args.strip()
            if first.startswith('"'):
                first = first[1:].split('"')[0]
            else:
                first = (first.split() or [""])[0]
            if first == arg_start if command == "include" else first.startswith(arg_start):
                return True
    return False


PATHS = gg.load_patterns(gg.PATHS_FILE.read_text(encoding="utf-8"))
ROOT = Path(__file__).resolve().parents[1]


def event(*labels):
    return {"pull_request": {"labels": [{"name": n} for n in labels]}}


def run(changed, diff, labels=()):
    """diff: (rc, text) golden_diff answers; None means it must not be run."""
    calls = []

    def fake(rng):
        calls.append(rng)
        assert diff is not None, "golden_diff must not run"
        return diff

    with tempfile.TemporaryDirectory() as d:
        ev = Path(d) / "event.json"
        ev.write_text(json.dumps(event(*labels)), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = gg.main(["--base-ref", "master", "--event", str(ev)], run_diff=fake, changed_files=changed)
    return rc, out.getvalue(), err.getvalue(), calls


class PathMatching(unittest.TestCase):
    def match(self, f):
        return bool(gg.decision_files([f], PATHS))

    def test_decision_files(self):
        for f in ["src/ops/generic/generic_cost.cpp", "src/ops/generic/selector_facts.h", "routes/gb202.json",
                  "routes/tuner/dense_tune.json", "src/core/data/gpu_facts.json",
                  "src/ops/generic/data/kernel_facts/a/b.json", "src/ops/generic/my_route_authorities.cpp",
                  "tests/ops/linear/tests.cmake"]:
            self.assertTrue(self.match(f), f)

    def test_other_files(self):
        for f in ["README.md", "src/ops/generic/generic_gemm_q8.cu", "src/core/data/other.json", "routesx/a.json",
                  "src/product/choice/choice.cpp"]:
            self.assertFalse(self.match(f), f)

    def test_device_files_with_host_decision_functions_are_decision_files(self):
        for f in ["src/ops/generic/generic_tiled.cu", "src/ops/generic/generic_staged.cu",
                  "src/ops/generic/generic_volta_hmma.cu", "src/ops/generic/generic_volta_cutlass.cu",
                  "src/ops/generic/generic_volta_gemv.cu", "src/ops/generic/ggml_mmq/ggml_vec.cu",
                  # the files these functions moved to (generic_routes.cpp, ggml_mmq_host.cpp,
                  # generic_volta_cutlass_sizes.cpp) match the src/ops/generic/*.cpp glob
                  "src/ops/generic/generic_routes.cpp", "src/ops/generic/ggml_mmq_host.cpp",
                  "src/ops/generic/generic_volta_cutlass_sizes.cpp"]:
            self.assertTrue(self.match(f), f)

    def test_glob_ends_are_anchored(self):
        rx = gg.glob_to_regex("src/*.h")
        self.assertTrue(rx.match("src/a.h"))
        self.assertFalse(rx.match("src/a.hpp"))  # not end-anchored: would match
        self.assertFalse(rx.match("xsrc/a.h"))  # a search instead of a match: would match
        self.assertFalse(gg.decision_files(["old/routes/a.json"], PATHS))

    def test_double_star(self):
        rx = gg.glob_to_regex("a/**/b.txt")
        self.assertTrue(rx.match("a/b.txt"))
        self.assertTrue(rx.match("a/x/y/b.txt"))
        self.assertFalse(gg.glob_to_regex("a/*.txt").match("a/x/b.txt"))

    def test_listed_files_exist(self):
        # a literal entry must name a tracked file, so a rename cannot drop out unseen
        for text, _ in PATHS:
            if not any(c in text for c in "*?"):
                self.assertTrue((ROOT / text).exists(), text)


# Files in the include closure that decide nothing: memory, I/O, hashing, timing, containers.
NOT_DECIDING = {
    "src/core/arena.cu", "src/core/arena.h", "src/core/cache_file.h", "src/core/checked.h",
    "src/core/cuda_error.h", "src/core/device.cu", "src/core/device.h", "src/core/file_io.h",
    "src/core/hex.h", "src/core/host_pages.cpp", "src/core/host_pages.h", "src/core/per_device.h",
    "src/core/host_cpu_wait.h",  # how a thread waits for the GPU: device.cu's synchronize()
    # what the host has left, which a page-locked buffer asks before it takes its pages
    "src/core/host_memory.cpp", "src/core/host_memory.h", "src/core/parse.h",
    "src/core/sha256.cpp", "src/core/sha256.h",
    "src/core/per_device.cpp",  # the current device's ordinal (cudaGetDevice) for PerDevice (#620)
    "src/core/device_class_asks.h",  # how often a thread asked for its board, for the tests
    "src/core/sys.cpp", "src/core/sys.h", "src/core/tensor.cpp", "src/core/tensor.h",
    "src/core/tune_timer.cu", "src/core/tune_timer.h", "src/core/filler_step.h", "src/core/units.h",
    "src/core/weight_view.cpp", "src/core/weight_view.h",
    # generic_gemm.cpp records capture IDs for the offline replay audit. The graph runner
    # and its NVTX ranges observe launches and do not supply a selector input.
    "src/core/decode_graph.cpp", "src/core/decode_graph.h", "src/core/nvtx.h",
    # the kernel warm-up's recording: moe.cpp and route_duel_run.cpp ask whether the stream they are
    # given is one, to launch and to record as outside it
    "src/core/kernel_recording.cpp", "src/core/kernel_recording.h",
    "src/core/cuda_stream.h",  # the cudaStream_t handle type for host-only builds (#675)
    # the plan's prefill route query (#613 PR-9): it asks route_query for the configuration
    # choice's prefill estimate, product side; the selector goldens do not link it
    "src/runtime/engine/plan_prefill_routes.cpp",
    # the dry run's workspace query (#615 W2): it reads the route pins to size the MoE path a
    # start takes (#844), it decides no route; the selector goldens do not call it
    "src/runtime/engine/plan_workspace.cpp",
    # rmsnorm_rope's fused-width bound (#661): it reads route_cost_constants.h for its pending fit and
    # decides the rope fusion of Qwen's text attention, not a linear route; the golden test does not
    # call it
    "src/ops/rmsnorm_rope/rmsnorm_rope.cpp",
    # device code reached through the listed ggml_mmq.cu / generic_gemm.cpp: it computes, the
    # selector reads none of its constants
    "src/ops/generic/generic_staged.cuh", "src/ops/generic/generic_tiled.cuh",
    "src/ops/generic/generic_volta_hmma.cuh",  # kernel templates of the listed generic_*.cu files
    # its decoders of the block formats (codec_traits<C>), and the int8 tiles they were written for
    "src/ops/generic/generic_w4a8.cuh", "src/ops/generic/generic_w4a8.cu",
    "src/ops/common/e2m1.cuh", "src/ops/common/fp8_e4m3.cuh", "src/ops/common/memory.cuh",
    "src/ops/common/mma.cuh", "src/ops/generic/generic_gemm.cuh", "src/ops/generic/ggml_iq_tables.cuh",
    "src/ops/linear/fp8/fp8_a16_codec.cuh",
    "src/ops/linear/fp8/fp8_geometry.h",  # shapes as constants
    "src/ops/linear/fp8/fp8_format.cpp",  # checks a weight's planes
    # per-op API headers and helpers pulled in beside the selector: they decide nothing
    "include/ninferno/ops/gated_delta_net.h",
    "include/ninferno/ops/gemma4_attention.h", "include/ninferno/ops/gemma4_fused.h",
    "include/ninferno/ops/gemma4_moe.h", "include/ninferno/ops/linear_add.h",
    "include/ninferno/ops/rmsnorm.h", "include/ninferno/ops/silu_mul.h", "include/ninferno/ops/sparse_moe.h",
    "src/artifact/file_io.cpp", "src/artifact/file_io.h", "src/artifact/framing.h",  # artifact reading
    "src/artifact/reader.cpp", "src/artifact/reader.h", "src/artifact/source_identity.cpp",
    "src/artifact/source_identity.h",
    "src/artifact/schema.cpp", "src/artifact/schema.h",  # file layout, not format facts
    "src/core/ascii.h", "src/ops/common/math.cuh", "src/ops/common/math.h", "src/ops/common/warp.cuh",
    # The FP8 packer reduces magnitudes in device code after selection.
    "src/ops/common/warp_magnitude.cuh",
    "src/ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_simt.cuh", "src/ops/gdn_input_proj/gdn_conv.cuh",
    # The ordered input tile materializes the same x values before route resolution.
    "src/ops/launcher/gather_k.cu", "src/ops/launcher/gather_k.h",
    # the GDN control's kernel split in K: gdn_control_splits chooses between it and the SIMT form, no
    # linear route
    "src/ops/common/rowsplit_mma.cuh", "src/ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_split_k.cu",
    "src/ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_split_k.cuh",
    "src/ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_split_k.h",
    "src/ops/gdn_input_proj/gdn_projected_conv.cu", "src/ops/gdn_input_proj/gdn_projected_conv.h",
    "src/ops/generic/segmented_gating.cu",  # kernel
    # Interleaved post-projection gates compute g and beta only. No linear route reads these.
    "src/ops/launcher/gdn_gating.h", "src/ops/launcher/gdn_gating.cu", "src/ops/kernel/gdn_gating.cuh",
    # the companion of the decode graphs: a kernel beside them, launched by no route. What it gives a
    # call of the ring tile is the duel's (route_duel.cpp) and the verify rule's, which know the boards
    # that run one by weight_walk_shape.*
    "src/core/weight_peak.cu", "src/core/weight_peak.h",  # the value of a bound; whether there is one: weight_view
    "src/core/weight_walk.cu", "src/core/weight_walk.h",
    # the FP8 tiles' kernels; admission: generic_fp8_block.cpp
    "src/ops/generic/generic_fp8_block.cu", "src/ops/generic/generic_fp8_row.cu",
    "src/ops/fp8_pairs/fp8_pairs.cu",
    # the two-row FP4 tile: launched in the place of the wide tile's NVFP4 kernels; the admission is
    # generic_wide.cpp's
    "src/ops/fp4_pairs/fp4_pairs.cu",
    "src/ops/generic/generic_tile_finish.cuh",  # the epilogue the TMA tiles share
    # the ring tile's kernels; admission: generic_ring.cpp
    "src/ops/generic/generic_ring.cu", "src/ops/generic/generic_ring.cuh",
    "src/ops/generic/generic_ring_codecs.cuh", "src/ops/generic/generic_ring_launch.cuh",
    "src/ops/generic/generic_ring_quantize.cuh", "src/ops/generic/generic_ring_e4m3.cuh",
    "src/ops/generic/generic_ring_iq3s.cu", "src/ops/generic/generic_ring_iq3xxs.cu",
    "src/ops/generic/generic_ring_iq4xs.cu", "src/ops/generic/generic_ring_q4k.cu",
    "src/ops/generic/generic_ring_q5k.cu", "src/ops/generic/generic_ring_q6k.cu",
    "src/ops/generic/generic_ring_q8.cu", "src/ops/generic/generic_ring_iq4nl.cu",
    "src/ops/generic/generic_ring_q3k.cu", "src/ops/generic/generic_ring_q2k.cu",
    "src/ops/generic/generic_ring_iq2xxs.cu", "src/ops/generic/generic_ring_iq2xs.cu",
    "src/ops/generic/generic_ring_iq2s.cu", "src/ops/generic/generic_ring_iq1s.cu",
    "src/ops/generic/generic_ring_iq1m.cu", "src/ops/generic/generic_ring_q40.cu",
    "src/ops/generic/generic_ring_nvfp4.cu", "src/ops/generic/generic_ring_q4.cu",
    # the wide tile's kernels; admission: generic_wide.cpp
    "src/ops/generic/generic_wide.cu", "src/ops/generic/generic_wide.cuh",
    "src/ops/generic/generic_wide_call.cuh", "src/ops/generic/generic_wide_codebook.cu",
    "src/ops/generic/generic_wide_codecs.cuh",
    "src/ops/generic/generic_wide_ggml32.cu", "src/ops/generic/generic_wide_kquant.cu",
    "src/ops/generic/generic_wide_nvfp4.cu", "src/ops/generic/generic_wide_u4.cu",
    "src/ops/generic/generic_wide_launch.cuh",
    # the per-format dispatcher consumes a route; the generic selector (listed) makes the golden choice
    # Short Q8 emits a selected sixteen-warp Store. Its occupancy check only
    # declines that emission and never changes the generic launch_answer.
    "src/ops/linear/q8/q8_short.cu",
    "src/ops/linear/linear.cpp", "src/ops/linear/linear_registry.h",
    # consumers of a route or a board fact (found by the reverse check): they ask the selector,
    # route_pins or machine_facts and act on the answer; the golden is made in the listed files
    "src/ops/pruned_head/pruned_head.cpp",  # asks for the head's route, to sum in its order
    "src/models/gemma4/load_target.cpp", "src/models/qwen3_5/execution/parameters.cpp",  # model load
    "src/ops/attn_input_proj/fp8/fp8_attn_input_plan.cpp",  # per-op plans
    "src/ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.cpp",
    "src/ops/gdn_input_proj/fp8/fp8_gdn_input_plan.cpp",
    "src/ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.cpp",
    "src/ops/linear_add/nvfp4/nvfp4_linear_add_plan.cpp",
    "src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.cpp",
    "src/ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.cpp",
    "src/ops/linear/fp8/fp8_dispatch.cpp", "src/ops/linear/nvfp4/nvfp4_dispatch.cpp",  # dispatch
    "src/ops/moe/moe.cpp", "src/ops/wrapper/attn_input_proj.cpp",  # op wrappers
    "src/ops/wrapper/candidate_selector.cpp", "src/ops/wrapper/embedding.cpp",
    "src/ops/wrapper/gdn_input_proj.cpp", "src/ops/wrapper/linear_add.cpp",
    "src/ops/wrapper/linear_swiglu.cpp",
    # The PLE return projection consumes the chosen BF16 Store schedule. It does not feed
    # a new schedule or cost to the selector.
    "src/ops/gemma4_fused/ple_projection.cu",
    # Inkling 2 asks for each original projection's route and combines launches only when both
    # answers use the same RegisterMma schedule. The selector never calls this consumer.
    "src/ops/inkling2/control_pair.cpp",
    # The GDN emitter also consumes both selected Store routes. No selector calls it.
    "src/ops/gdn_gating_proj/gdn_control_pair.cu",
    # The Inkling sink emits the BF16 Store schedule that launch_answer returned.
    # It consumes the selected geometry. No selector calls this emitter.
    "src/ops/inkling2/sink.cu",
    # Gemma 4 PLE only consumes the gate projection's existing launch_answer. It fuses the
    # epilogue for the returned RegisterMma schedule and cannot change the selector's answer.
    # Gemma 4 emits a prepared q8_1 only for a GGML Vec answer. The ordinary GeGLU run
    # still resolves its route. No selector calls this producer or reads its launch decision.
    "src/ops/gemma4_fused/gemma4_fused.cu",
    # plan_facts also restates the MoE W4A8 bank refusal (ExpertRoutes); no selector golden reads it.
    "src/product/plan/plan_facts.cpp", "src/spec/round_cost.cpp",  # plan, spec costs
    # the round's price: it asks the dispatch's rules which route a call takes, it gives none
    "src/spec/analyzer_price.cpp",
    # the plan document: it reads machine_facts' rows only to name a listed variant's subsystem in
    # the device block (#903); it decides nothing
    "src/product/plan/plan_quants.cpp",
    "src/runtime/engine/engine.cpp", "src/runtime/engine/model_instance.cpp",  # engine setup
    "src/runtime/engine/warmup_widths.cpp",
    # the configuration choice (product code): the golden test links core and ops only, so nothing here
    # can move a selector golden
    "src/product/choice/choice.cpp",
    # the drafter pair registry (spec): it reads the board registry to count cards (#692); the golden
    # test does not link spec, so nothing here can move a selector golden
    "src/spec/pairs.cpp",
}
# Includes that resolve to no tracked file: generated at build time (name -> the generator input,
# which must be listed) or third-party code.
GENERATED = {
    "core/board_registry_rows.inc": "cmake/BoardRegistry.cmake",
    "core/embedded_gpu_facts.h": "src/core/embedded_gpu_facts.h.in",
    "core/embedded_sm_rate_facts.h": "src/core/embedded_sm_rate_facts.h.in",
    "core/embedded_isa_facts.h": "src/core/embedded_isa_facts.h.in",
    "core/embedded_dram_latency_facts.h": "src/core/embedded_dram_latency_facts.h.in",
    "core/arch_registry_rows.inc": "cmake/BoardRegistry.cmake",  # rows of the "archs" array of gpu_facts.json
    # which sm_*.txt snapshots are embedded is decided by sources.cmake (listed too)
    "ops/generic/embedded_kernel_facts.h": "src/ops/generic/embedded_kernel_facts.h.in",
}
THIRD_PARTY = ("ggml-cuda/", "nlohmann/", "cutlass/")
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)
SOURCE_EXT = (".h", ".hpp", ".cuh", ".cpp", ".cu", ".cc")


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if f]


def include_closure(files):
    """Files reachable from every listed file: its #includes and the .cpp/.cu beside each header."""
    known = set(files)
    seen, todo, unresolved = set(), gg.decision_files(files, PATHS), set()
    todo.append("tests/ops/linear/test_selector_golden.cpp")  # the golden producer
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        if not f.endswith(SOURCE_EXT):
            continue
        stem = Path(f).with_suffix("").as_posix()
        todo += [stem + e for e in SOURCE_EXT if stem + e in known]
        if f.startswith("include/ninferno/"):  # public header -> its implementation under src/
            impl = "src/" + stem[len("include/ninferno/"):]
            todo += [impl + e for e in SOURCE_EXT if impl + e in known]
        for name in INCLUDE.findall((ROOT / f).read_text(encoding="utf-8", errors="replace")):
            for base in (Path(f).parent.as_posix(), "src", "include", "tests", ""):
                cand = (Path(base) / name).as_posix()
                if cand in known:
                    todo.append(cand)
                    break
            else:
                unresolved.add(name)
    return seen, unresolved


class Closure(unittest.TestCase):
    def test_every_reached_file_is_listed_or_named_not_deciding(self):
        closure, _ = include_closure(tracked())
        self.assertGreater(len(closure), 50)
        missing = sorted(f for f in closure if f not in NOT_DECIDING and not gg.decision_files([f], PATHS))
        self.assertEqual(missing, [], "add to tools/audit/decision_paths.txt, or to NOT_DECIDING if it decides nothing")

    def test_not_deciding_files_exist_and_are_unlisted(self):
        files = set(tracked())
        for f in NOT_DECIDING:
            self.assertIn(f, files)
            self.assertFalse(gg.decision_files([f], PATHS), f)

    def test_unresolved_includes_are_generated_listed_or_third_party(self):
        _, unresolved = include_closure(tracked())
        for name in sorted(unresolved):
            if name in GENERATED:
                self.assertTrue(gg.decision_files([GENERATED[name]], PATHS), GENERATED[name])
        for name, gen in GENERATED.items():
            self.assertTrue((ROOT / gen).exists(), gen)
        # a quoted project include nothing resolves would be a hole in the walk
        quoted = set()
        for f in include_closure(tracked())[0]:
            if f.endswith(SOURCE_EXT):
                text = (ROOT / f).read_text(encoding="utf-8", errors="replace")
                quoted |= set(re.findall(r'^\s*#\s*include\s*"([^"]+)"', text, re.M))
        for name in sorted(quoted & unresolved):
            self.assertTrue(name in GENERATED or name.startswith(THIRD_PARTY), f"unresolved include {name}")


# The completeness walk. The include closure above finds the headers the selector compiles in; this
# finds the rest of what a golden depends on: the sources the linked libraries are built from
# (src/core and src/ops, as their CMake lists name them) and the non-code files the build or the
# run reads (CMake files, generator templates, JSON tables). Each candidate is listed in
# decision_paths.txt, or named here with the reason it cannot move a selector golden. A new
# decision file that is in neither place fails with its name: decide, then list it in
# decision_paths.txt or add a line below.
#
# Scope: the golden is tests/ops/linear/selector_golden, made by ninferno_selector_golden_test,
# which links ninferno_core, ninferno_ops and ninferno_ggml_mmq. Other libraries (models, runtime,
# serve, spec, chat, ui, product plan) are not linked into it. Offline tools that write listed data
# (tools/kernel_facts, tools/bench/r8_decode_table.py, route_table_merge.py, moe_tune_to_table.py)
# are run by hand, not by the build; what they write is listed, so a change shows in that file.
EXCLUDED = [
    ("**/*.cu", "device code: kernels compute the route they are given; what a kernel costs the selector "
                "(registers, spills) is read from the kernel-facts snapshots, which are listed, and a kernel "
                "change that moves them fails ninferno_kernel_facts_test until they are regenerated. A .cu "
                "file that also defines a host function the selector calls is NOT covered by this line: it "
                "is listed in decision_paths.txt, and HostFunctions below finds a new one by name"),
    ("**/*.cuh", "device code, as .cu"),
    ("src/core/cyclic_kv_cache.cpp", "KV cache state"), ("src/core/paged_kv_cache.cpp", "KV cache state"),
    ("src/core/host_kv_arena.cpp", "KV cache state"), ("src/core/linear_attention_state.cpp", "state"),
    ("src/core/board_heat.cpp", "the driver's thermal slowdown, for the rests of spec-tune"),
    ("src/core/host_memory.cpp", "host memory"), ("src/core/host_pages.cpp", "host memory"),
    ("src/core/host_worker_pool.cpp", "host threads"),
    ("src/core/decode_graph.cpp", "CUDA graph capture"), ("src/core/debug_poison.cpp", "debug"),
    ("src/core/kernel_recording.cpp", "CUDA graph capture, for the kernel warm-up"),
    ("src/core/gdn_replay_records.cpp", "state records"),
    ("src/core/ggml_block_layout.cpp", "GGUF block byte ranges and a published row's bytes (the converter, "
                                       "the expert offload's CPU path): bytes, no route"),
    ("src/ops/host_moe/host_moe.cpp", "the expert offload's CPU workers (ggml dots on mapped experts): "
                                      "arithmetic for an opt-in path, no route"),
    ("src/ops/moe/moe_*_body.inc", "a routed-expert kernel's body, included into its plain and its "
                                   "relocated kernel (#1571): kernel code, no table"),
    ("src/core/data/isa_probe/*", "raw ISA probe output the rows were read from"),
    ("src/core/data/warp_inflight/*", "raw bytes-in-flight probe output the SM rate facts rows "
                                       "were read from (sm_rate_facts.json is listed)"),
    ("src/ops/generic/data/frame_reads/*", "the kernels that may read their thread's frame inside a hot "
                                           "loop and how often (tools/kernel_facts/frame_reads.py, "
                                           "ninferno_frame_reads_test): a check of compiled code that no "
                                           "selector reads"),
    ("src/core/device_traits.cpp", "reads the driver (display, WDDM) for the plan, not the selector"),
    ("src/core/gate_atlas.cpp", "audit table that calls the gate; the gate's rule is in a listed header"),
    ("src/ops/*/*/shapes/*.cpp", "per-shape tables of the per-format dispatch; the generic selector, "
                                 "which makes the golden choice, does not call them"),
    ("src/ops/**/*_dispatch.cpp", "per-format dispatch: it runs a route"),
    ("src/ops/**/*_format.cpp", "weight geometry checks"),
    ("src/ops/**/*plan.cpp", "per-op plans: they ask the selector and act on the answer"),
    ("src/ops/wrapper/*.cpp", "op wrappers"),
    ("src/ops/context_kv_materialize/*.cpp", "not the linear projection"),
    ("src/ops/kv_cache/**", "not the linear projection"),
    ("src/ops/linear_attention/**", "not the linear projection"),
    ("src/ops/linear_topk/*.cpp", "not the linear projection"),
    ("src/ops/rmsnorm_rope/*.cpp", "not the linear projection"),
    ("src/ops/softmax_attention/**", "attention, not the linear projection"),
    ("src/ops/moe/moe_tune.cpp", "load-time MoE tuner (times plans); no selector golden reads it"),
    ("src/ops/moe/moe_cost.cpp", "MoE stage prices and their candidate report (#683): a lower bound "
                                 "that no plan selects by; only its test and replica read it"),
    ("cmake/Dependencies.cmake", "third-party fetch"), ("cmake/GitCommit.cmake", "version string"),
    ("cmake/Windows.cmake", "Windows toolchain"), ("cmake/windows-utf8.manifest", "Windows manifest"),
    ("cmake/NInfernoTargets.cmake", "compile flags (-lineinfo, archive kind, RDC) and the per-arch source "
                                    "filter; the selector's NINFERNO_WITHOUT_NVFP4 macro comes from the "
                                    "root CMakeLists.txt (listed), the filter alone cannot move a golden "
                                    "(a base build that stopped filtering would not compile), and a flag "
                                    "that moves SASS shows in the kernel-facts snapshot test; also the "
                                    "test link mode's redirects (NINFERNO_SHARED_OP_TESTS), which link "
                                    "the same objects"),
    ("cmake/SharedTestLibrary.cmake", "test-tree link mode (NINFERNO_SHARED_OP_TESTS): the same objects "
                                      "in one shared library, -fPIC only; no selector input"),
    ("src/CMakeLists.txt", "target wiring"),
    ("src/*/CMakeLists.txt", "build files of libraries the golden test does not link"),
    ("src/models/**", "model programs: not linked into the golden test"),
    ("src/ops/**/sources.cmake", "source lists of the per-op libraries: they run a route"),
    ("src/ops/CMakeLists.txt", "target wiring of ninferno_ops (the selector's own lists are listed)"),
    ("src/chat/**", "chat conventions: not linked into the golden test"),
    ("src/spec/**", "speculation data: not linked into the golden test"),
    ("src/ui/**", "web UI: not linked into the golden test"),
]
EXCLUDED_RX = [(g, gg.glob_to_regex(g), why) for g, why in EXCLUDED]
NON_CODE_EXT = (".json", ".inc", ".in", ".cmake", ".txt", ".html", ".manifest", ".csv", ".tsv", ".def", ".yaml",
                ".yml", ".toml")
SOURCE_LIST_ROOTS = ("src/core", "src/ops")
LISTED_SOURCE = re.compile(r'["\s]((?:\$\{CMAKE_CURRENT_LIST_DIR\}/)?[\w/.\-]+\.(?:cpp|cu))\b')


def library_sources(files):
    """The .cpp/.cu files that the CMake lists of src/core and src/ops name."""
    known, out = set(files), set()
    for cm in files:
        base = Path(cm).parent.as_posix()
        if not (cm.startswith(SOURCE_LIST_ROOTS) and (cm.endswith(".cmake") or cm.endswith("CMakeLists.txt"))):
            continue
        text = (ROOT / cm).read_text(encoding="utf-8", errors="replace")
        for name in LISTED_SOURCE.findall(text):
            cand = f"{base}/{name.replace('${CMAKE_CURRENT_LIST_DIR}/', '')}"
            if cand in known:
                out.add(cand)
    return out


def decision_candidates(files):
    """Library sources and non-code build/run inputs that can matter to a golden."""
    cands = set(library_sources(files))
    for f in files:
        if f.startswith("src/ui/third_party/"):
            continue
        in_tree = f.startswith(("src/", "cmake/", "include/")) or f == "CMakeLists.txt"
        if in_tree and (f.endswith(NON_CODE_EXT) or Path(f).name == "CMakeLists.txt"):
            cands.add(f)
    return cands


def unaccounted(files):
    return sorted(f for f in decision_candidates(files)
                  if f not in NOT_DECIDING and not gg.decision_files([f], PATHS)
                  and not any(rx.match(f) for _, rx, _ in EXCLUDED_RX))


# The libraries the golden links: ninferno_ops and ninferno_core, ninferno_ggml_mmq, plus what they link
# (ninferno_core PUBLIC-links ninferno_core_host, src/core/CMakeLists.txt; ninferno_ops links
# ninferno_ops_non_rdc, src/ops/CMakeLists.txt), and the selector's host objects, which ninferno_ops
# holds and the host twin links (ninferno_ops_host_objects, ninferno_ops_host: the whole of src/ops in
# a decisions-only tree, src/ops/generic/host_sources.cmake). Third-party targets are out of scope.
DECISION_TARGETS = {"ninferno_ops", "ninferno_core", "ninferno_core_host", "ninferno_ggml_mmq",
                    "ninferno_ops_non_rdc", "ninferno_ops_host_objects", "ninferno_ops_host"}
# Commands that set a define on a named target or source; set_target_properties / set_property /
# target_compile_options count only when they carry a define.
DEFINE_COMMANDS = {"target_compile_definitions", "set_source_files_properties", "set_target_properties",
                   "set_property", "target_compile_options"}
# Directory-scope commands: they reach every target of the directory (and below), named or not.
DIRECTORY_DEFINE_COMMANDS = {"add_compile_definitions", "add_definitions"}
VALUE_KEYWORDS = {"PRIVATE", "PUBLIC", "INTERFACE", "PROPERTIES", "PROPERTY", "APPEND", "BEFORE", "TARGET_DIRECTORY"}
HAS_D_FLAG = re.compile(r"(?<![\w.])[-/]D[A-Za-z_]")  # -DNAME or /DNAME in an option or flags string
PATH_PREFIXES = re.compile(r"\$\{(?:CMAKE_CURRENT_LIST_DIR|PROJECT_SOURCE_DIR|CMAKE_CURRENT_SOURCE_DIR|"
                           r"CMAKE_SOURCE_DIR)\}/")
# CMake files that set a define on a decision source or target, or at directory scope, and are not
# listed, each with its reason.
DEFINE_INJECTORS_ALLOWED = {
    "src/ops/softmax_attention/sources.cmake":
        "NINFERNO_VOLTA_SPLITD / FLASH_NAMESPACE on the Volta split-D attention kernel (ninferno_ops): "
        "a kernel the route selector does not read",
    "src/runtime/CMakeLists.txt":
        "version, PTX and architecture strings on the decision fingerprint (runtime layer, not linked "
        "into the golden test)",
    "apps/CMakeLists.txt":
        "the version string on the program executables, set in a foreach over their names (a variable "
        "target the scan cannot resolve): executables, not decision libraries",
    "src/ops/host_moe/sources.cmake":
        "NINFERNO_HAVE_GGML_CPU on ninferno_ops where the compiler builds ggml's AVX2 dots: it only "
        "gates the opt-in CPU expert path (host_moe.cpp), which the route selector does not read",
    "cmake/Windows.cmake":
        "MSVC platform macros only (NOMINMAX, WIN32_LEAN_AND_MEAN, _CRT_SECURE_NO_WARNINGS, "
        "_USE_MATH_DEFINES, a CCCL warning switch): no value reaches a selector decision",
}


def define_injectors(files, patterns, read=None):
    """{CMake file: why} for every tracked, unlisted .cmake / CMakeLists.txt that sets a compile
    definition (a) at directory scope (add_compile_definitions, add_definitions, -D in
    add_compile_options or CMAKE_*_FLAGS, set_property(DIRECTORY ...), set_directory_properties), which
    reaches the decision targets of its directory without naming them, or (b) on a listed decision
    source, a golden library target (DECISION_TARGETS) or a `${...}` target (unknown, so counted).
    Source names are resolved against the file's directory and the repository root."""
    read = read or (lambda f: (ROOT / f).read_text(encoding="utf-8", errors="replace"))
    listed = {f for f in files if any(rx.match(f) for _, rx in patterns)}
    out = {}
    for cm in files:
        name = Path(cm).name
        if not (name.endswith(".cmake") or name == "CMakeLists.txt") or "third_party/" in cm or cm in listed:
            continue
        base = Path(cm).parent.as_posix()
        for command, args, _ in cmake_commands(read(cm)):
            has_d = bool(HAS_D_FLAG.search(args))
            has_defs = "COMPILE_DEFINITIONS" in args
            words = args.split()
            first = words[0] if words else ""
            if command in DIRECTORY_DEFINE_COMMANDS:
                out.setdefault(cm, f"{command} at directory scope")
            elif command == "add_compile_options" and has_d:
                out.setdefault(cm, "add_compile_options carries a -D at directory scope")
            elif command in ("set", "string") and has_d and re.search(r"CMAKE_\w*FLAGS", args):
                out.setdefault(cm, f"{command} adds a -D to CMAKE_*_FLAGS (directory scope)")
            elif command == "set_directory_properties" and (has_defs or has_d):
                out.setdefault(cm, "set_directory_properties sets a define at directory scope")
            elif command == "set_property" and first == "DIRECTORY" and (has_defs or has_d):
                out.setdefault(cm, "set_property(DIRECTORY ...) sets a define at directory scope")
            elif command in DEFINE_COMMANDS:
                if command == "target_compile_options" and not has_d:
                    continue
                if command in ("set_target_properties", "set_property") and not (has_defs or has_d):
                    continue
                in_head = True  # the target / source names, before the keyword that opens the values
                for tok in re.split(r'[\s;"()]+', args):
                    tok = PATH_PREFIXES.sub("", tok)
                    if not tok:
                        continue
                    in_head = in_head and tok not in VALUE_KEYWORDS
                    if tok in DECISION_TARGETS:
                        out.setdefault(cm, f"{command} names target {tok}")
                    elif in_head and tok.startswith("${") and tok.endswith("}"):
                        out.setdefault(cm, f"{command} names a target or source by variable {tok}")
                    elif any(os.path.normpath(os.path.join(d, tok)).replace("\\", "/") in listed
                             for d in (base, ".")):
                        out.setdefault(cm, f"{command} names the decision source {tok}")
    return out


class Completeness(unittest.TestCase):
    def test_every_decision_candidate_is_listed_or_excluded_with_a_reason(self):
        missing = unaccounted(tracked())
        self.assertEqual(missing, [], "these files can feed a selector golden and are neither in "
                         "tools/audit/decision_paths.txt nor excluded (with a reason) in EXCLUDED: "
                         + ", ".join(missing))

    def test_a_new_decision_file_is_caught_by_name(self):
        new = ["src/ops/generic/data/new_table.json", "src/core/data/other_facts.json",
               "src/ops/generic/new_table.inc"]
        self.assertEqual(unaccounted(tracked() + new), sorted(new))

    def test_exclusions_match_something_and_name_a_reason(self):
        files = tracked()
        for glob, rx, why in EXCLUDED_RX:
            self.assertTrue(why.strip(), glob)
            self.assertTrue(any(rx.match(f) for f in files), f"{glob} matches no tracked file")

    def test_the_gate_guards_itself(self):
        # a PR that edits the manifest, the gate, its diff tool, its workflow or its tests is a
        # decision-path change: it needs a golden change or the label, and the reviewer sees it
        for f in gg.GATE_FILES:
            self.assertTrue(gg.decision_files([f], PATHS), f)
            self.assertTrue((ROOT / f).exists(), f)

    def test_build_inputs_of_the_embedded_kernel_facts_and_the_direct_selector_inputs(self):
        for f in ("src/ops/generic/sources.cmake", "src/ops/generic/host_sources.cmake",
                  "src/ops/generic/embedded_kernel_facts.h.in",
                  "src/ops/generic/data/kernel_facts/sm_120a.txt", "CMakeLists.txt",
                  "src/core/mmq_columns.h", "src/core/measured_boards.h"):
            self.assertTrue(gg.decision_files([f], PATHS), f)

    def test_the_default_route_dir_define_is_a_decision_path(self):
        # the selector's tuning reads its routes through route_table_dir(), which falls back to the
        # define, set with the selector's host objects
        self.assertTrue(gg.decision_files(["src/ops/generic/host_sources.cmake"], PATHS))
        self.assertIn("NINFERNO_DEFAULT_ROUTE_DIR",
                      (ROOT / "src/ops/generic/host_sources.cmake").read_text(encoding="utf-8"))
        self.assertIn("NINFERNO_DEFAULT_ROUTE_DIR", (ROOT / "src/ops/route_table.cpp").read_text(encoding="utf-8"))
        self.assertIn("route_table_dir()",
                      (ROOT / "src/ops/generic/generic_tune.cpp").read_text(encoding="utf-8"))
        # the other source-list files stay excluded: they only say which files are compiled
        self.assertFalse(gg.decision_files(["src/ops/CMakeLists.txt"], PATHS))

    def test_no_unlisted_cmake_file_injects_a_define_into_decision_code(self):
        found = define_injectors(tracked(), PATHS)
        self.assertEqual(sorted(set(DEFINE_INJECTORS_ALLOWED) - set(found)), [], "stale allow-list entry")
        stray = {f: why for f, why in found.items() if f not in DEFINE_INJECTORS_ALLOWED}
        self.assertEqual(stray, {}, "these CMake files set a compile definition on a decision source or on "
                         "ninferno_ops / ninferno_core / ninferno_ggml_mmq and are neither in "
                         "tools/audit/decision_paths.txt nor in DEFINE_INJECTORS_ALLOWED (with a reason)")

    def test_the_define_injector_scan_catches_host_sources_cmake_when_unlisted(self):
        without = [p for p in PATHS if p[0] != "src/ops/generic/host_sources.cmake"]
        self.assertEqual(len(without), len(PATHS) - 1)
        found = define_injectors(tracked(), without)
        self.assertIn("src/ops/generic/host_sources.cmake", found)
        self.assertNotIn("src/ops/generic/host_sources.cmake", define_injectors(tracked(), PATHS))

    def test_the_define_injector_scan_sees_directory_scope_and_closure_targets(self):
        files = {
            "a/x.cmake": 'add_compile_definitions(NOMINMAX)\n',
            "b/CMakeLists.txt": 'add_definitions(-DX=1)\n',
            "c/x.cmake": 'add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-DX=1>")\n',
            "d/x.cmake": 'string(APPEND CMAKE_CXX_FLAGS " -DX=1")\n',
            "e/x.cmake": 'set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DX=1")\n',
            "f/x.cmake": 'set_property(DIRECTORY PROPERTY COMPILE_DEFINITIONS X=1)\n',
            "g/x.cmake": 'set_directory_properties(PROPERTIES COMPILE_DEFINITIONS X=1)\n',
            "h/x.cmake": 'target_compile_definitions(ninferno_core_host PRIVATE X=1)\n',
            "i/x.cmake": 'target_compile_definitions(ninferno_ops_non_rdc PRIVATE X=1)\n',
            "j/x.cmake": 'target_compile_options(ninferno_ops PRIVATE -DX=1)\n',
            "k/x.cmake": 'foreach(t a b)\n  target_compile_definitions(${t} PRIVATE X=1)\nendforeach()\n',
            "l/x.cmake": 'set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/r.cpp" PROPERTIES '
                         'COMPILE_DEFINITIONS X=1)\n',
            "m/x.cmake": 'set_source_files_properties("${CMAKE_SOURCE_DIR}/m/r.cpp" PROPERTIES '
                         'COMPILE_DEFINITIONS X=1)\n',
            # not injections
            "n/x.cmake": 'add_compile_options(/utf-8 -O2)\n',
            "o/x.cmake": 'target_compile_options(ninferno_ops PRIVATE -O2)\n',
            "p/x.cmake": 'target_compile_definitions(my_exe PRIVATE V="${PROJECT_SOURCE_DIR}")\n',
            "q/x.cmake": 'set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2")\n',
        }
        pats = [("l/r.cpp", gg.glob_to_regex("l/r.cpp")), ("m/r.cpp", gg.glob_to_regex("m/r.cpp"))]
        found = define_injectors(list(files) + ["l/r.cpp", "m/r.cpp"], pats, read=files.__getitem__)
        expect = [f for f in files if f[0] in "abcdefghijklm"]
        self.assertEqual(sorted(found), sorted(expect))

    def test_the_decision_targets_cover_the_link_closure_of_the_golden_libraries(self):
        def text(f):
            return (ROOT / f).read_text(encoding="utf-8")
        self.assertRegex(text("src/core/CMakeLists.txt"),
                         r"target_link_libraries\(ninferno_core PUBLIC ninferno_core_host")
        self.assertIn("ninferno_ops_non_rdc", text("src/ops/CMakeLists.txt"))
        self.assertLessEqual({"ninferno_core_host", "ninferno_ops_non_rdc"}, DECISION_TARGETS)

    def test_the_define_injector_scan_sees_target_and_source_defines(self):
        files = {
            "a/CMakeLists.txt": 'target_compile_definitions(ninferno_ops PRIVATE X=1)\n',
            "b/x.cmake": 'set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/route_table.cpp" PROPERTIES\n'
                         '  COMPILE_DEFINITIONS "X=1")\n',
            "c/x.cmake": 'set_target_properties(ninferno_core PROPERTIES COMPILE_DEFINITIONS X=1)\n',
            "d/x.cmake": 'set_source_files_properties(other.cpp TARGET_DIRECTORY ninferno_ggml_mmq PROPERTIES\n'
                         '  COMPILE_DEFINITIONS X=1)\n',
            "e/x.cmake": '# target_compile_definitions(ninferno_ops PRIVATE X=1)\n',
            "f/x.cmake": 'target_compile_definitions(unrelated_test PRIVATE X=1)\n',
            "g/x.cmake": 'target_compile_options(ninferno_ops PRIVATE -O2)\n',
        }
        pats = [("b/route_table.cpp", gg.glob_to_regex("b/route_table.cpp"))]
        found = define_injectors(list(files) + ["b/route_table.cpp"], pats, read=files.__getitem__)
        self.assertEqual(sorted(found), ["a/CMakeLists.txt", "b/x.cmake", "c/x.cmake", "d/x.cmake"])

    def test_the_shared_test_target_helpers_are_decision_paths(self):
        # ninferno_add_test / ninferno_add_op_test shape every test target, the golden producer included
        for f in ("tests/cmake/NInfernoTests.cmake", "tests/ops/linear/tests.cmake",
                  "tests/cmake/DecisionTests.cmake"):
            self.assertTrue(gg.decision_files([f], PATHS), f)
            self.assertTrue((ROOT / f).exists(), f)
        # the parent lists only wire targets in (every new host test edits them); the anchor is
        # one empty function; the other test lists under tests/cmake declare unrelated targets
        for f in ("tests/CMakeLists.txt", "tests/ops/tests.cmake", "tests/cmake/ops_shared_anchor.cpp",
                  "tests/cmake/CoreTests.cmake"):
            self.assertFalse(gg.decision_files([f], PATHS), f)

    def test_the_include_chain_still_reaches_the_golden_producer(self):
        # the parents are not decision paths, so a change that cuts the chain must fail here
        def text(f):
            return (ROOT / f).read_text(encoding="utf-8")
        # each link at the top level of its file (a CMake `include` inside if() or a comment is no link)
        for f, command, arg in (
                ("tests/CMakeLists.txt", "include", "cmake/NInfernoTests.cmake"),
                ("tests/CMakeLists.txt", "include", "ops/tests.cmake"),
                ("tests/ops/tests.cmake", "include", "${CMAKE_CURRENT_LIST_DIR}/linear/tests.cmake"),
                ("tests/ops/linear/tests.cmake", "ninferno_add_op_test", "ninferno_selector_golden_test"),
                # the host twin, in every test tree and alone in a decisions-only one
                ("tests/CMakeLists.txt", "include", "cmake/DecisionTests.cmake"),
                ("tests/decisions/CMakeLists.txt", "include",
                 "${PROJECT_SOURCE_DIR}/tests/cmake/DecisionTests.cmake"),
                ("tests/cmake/DecisionTests.cmake", "ninferno_add_test", "ninferno_selector_golden_host_test")):
            with self.subTest(f=f, arg=arg):
                self.assertTrue(reaches_at_top_level(text(f), command, arg))

    def test_the_include_chain_check_sees_comments_and_blocks(self):
        inc = "include(ops/tests.cmake)"
        for src in (inc + "\n", "project(x)\n" + inc + " # trailing\n", 'if(A)\nendif()\n' + inc + "\n"):
            with self.subTest(src=src):
                self.assertTrue(reaches_at_top_level(src, "include", "ops/tests.cmake"))
        for src in ("# " + inc + "\n", "#[[\n" + inc + "\n]]\n", "if(FALSE)\n  " + inc + "\nendif()\n",
                    "if(SOME_OPTION)\n  " + inc + "\nendif()\n",
                    "if(A)\n if(B)\n  " + inc + "\n endif()\nendif()\n",
                    "foreach(x a b)\n" + inc + "\nendforeach()\n",
                    'message("see " ")" )\n# ' + inc + "\n", "if(A)\n" + inc + "\nelse()\n" + inc + "\nendif()\n"):
            with self.subTest(src=src):
                self.assertFalse(reaches_at_top_level(src, "include", "ops/tests.cmake"))
        # an unconditional return() before the link stops the file; one after it, or inside if(), does not
        self.assertFalse(reaches_at_top_level("return()\n" + inc + "\n", "include", "ops/tests.cmake"))
        self.assertFalse(reaches_at_top_level("set(A 1)\nreturn ( )\n" + inc + "\n", "include", "ops/tests.cmake"))
        self.assertTrue(reaches_at_top_level(inc + "\nreturn()\n", "include", "ops/tests.cmake"))
        # a return() at any depth before the link counts: in an if, a loop, a block, a macro or function
        for pre in ("if(A)\nreturn()\nendif()\n", "foreach(x a)\nreturn()\nendforeach()\n",
                    "while(A)\nreturn()\nendwhile()\n", "block()\nreturn()\nendblock()\n",
                    "macro(stop)\nreturn()\nendmacro()\nstop()\n",
                    "function(stop)\nreturn()\nendfunction()\nstop()\n"):
            with self.subTest(pre=pre):
                self.assertFalse(reaches_at_top_level(pre + inc + "\n", "include", "ops/tests.cmake"))
        # an include names the path exactly, not by prefix; the target command matches by prefix
        self.assertFalse(reaches_at_top_level("include(ops/tests.cmake.bak)\n", "include", "ops/tests.cmake"))
        self.assertFalse(reaches_at_top_level("include(ops/tests.cmakeX OPTIONAL)\n", "include", "ops/tests.cmake"))
        self.assertTrue(reaches_at_top_level('include("ops/tests.cmake" OPTIONAL)\n', "include", "ops/tests.cmake"))
        self.assertTrue(reaches_at_top_level("ninferno_add_op_test(ninferno_selector_golden_test\n SOURCES x)\n",
                                             "ninferno_add_op_test", "ninferno_selector_golden_test"))
        # a `#` inside an argument list is a comment to the line end; the call goes on after it
        self.assertTrue(reaches_at_top_level("set(A b # c )\n  d)\n" + inc + "\n", "include", "ops/tests.cmake"))
        self.assertTrue(reaches_at_top_level("set(A b # return()\n  d)\n" + inc + "\n", "include", "ops/tests.cmake"))
        # a `#` inside a quoted argument is not a comment, and a block that was closed ends
        self.assertTrue(reaches_at_top_level('set(A "#x (")\n' + inc + "\n", "include", "ops/tests.cmake"))

    def test_workflow_reruns_on_label_events_and_on_edit_of_the_description_or_base(self):
        text = (ROOT / ".github/workflows/golden-gate.yml").read_text(encoding="utf-8")
        types = re.search(r"types:\s*\[([^\]]*)\]", text).group(1)
        for t in ("opened", "synchronize", "reopened", "labeled", "unlabeled", "edited"):
            self.assertIn(t, types)


# Host functions in device files. A .cu file in the selector's own directory can define host
# functions the selector calls (is this codec tiled, does this schedule fit, how big is the
# workspace); they are decisions, and the golden moves when they change. They are found by name,
# not by file: a function declared in a listed header under src/ops/generic and defined in a .cu
# file that is not listed fails the test, wherever it lives today and wherever it moves to.
# Launchers (launch_*) run a route and are not decisions.
HOST_FN_SCOPE = gg.glob_to_regex("src/ops/generic/**/*.cu*")  # .cu and .cuh
HOST_FN_HEADERS = gg.glob_to_regex("src/ops/generic/**/*.h")
HOST_FN_DECL = re.compile(r"^[ \t]*(?:\[\[nodiscard\]\]\s*)?(?:inline\s+|constexpr\s+|static\s+)*[\w:<>,*&\s]+?[\s*&]"
                          r"(\w+)\s*\([^;{]*\)\s*(?:const\s*)?(?:noexcept\s*)?;", re.M)
HOST_FN_DEF = re.compile(r"^(?![\s#/])(?!static\b|template\b|__)[\w:<>,*&\s]*?[\s*&](\w+)\s*\([^;{]*\)\s*"
                         r"(?:const\s*)?(?:noexcept\s*)?\{", re.M)
RUNS_A_ROUTE = "launch_"


def read_text(f, extra):
    return extra[f] if f in extra else (ROOT / f).read_text(encoding="utf-8", errors="replace")


def host_decision_functions(files, extra=None):
    """{unlisted .cu file: sorted names of host functions it defines that a listed header declares}."""
    extra = extra or {}
    declared = set()
    for f in files:
        if f.endswith(".h") and HOST_FN_HEADERS.match(f) and gg.decision_files([f], PATHS):
            declared |= set(HOST_FN_DECL.findall(read_text(f, extra)))
    declared -= {"if", "for", "while", "switch", "return", "sizeof", "decltype"}  # not functions
    out = {}
    for f in sorted(set(files) | set(extra)):
        if not (f.endswith((".cu", ".cuh")) and HOST_FN_SCOPE.match(f)) or gg.decision_files([f], PATHS):
            continue
        found = sorted(n for n in set(HOST_FN_DEF.findall(read_text(f, extra)))
                       if n in declared and not n.startswith(RUNS_A_ROUTE))
        if found:
            out[f] = found
    return out


class HostFunctions(unittest.TestCase):
    def test_no_unlisted_device_file_defines_a_host_function_the_selector_calls(self):
        self.assertEqual(host_decision_functions(tracked()), {},
                         "list these .cu files in tools/audit/decision_paths.txt (or move the host function "
                         "into a listed .cpp file)")

    def test_a_new_host_decision_function_in_a_device_file_is_caught(self):
        files = tracked()
        new = {"src/ops/generic/generic_new_kernel.cu":
               "namespace ninferno {\nbool tiled_fits(int schedule, WeightCodec codec) {\n    return true;\n}\n}\n"}
        self.assertEqual(host_decision_functions(files, new),
                         {"src/ops/generic/generic_new_kernel.cu": ["tiled_fits"]})

    def test_a_member_of_a_device_class_is_not_a_host_function(self):
        new = {"src/ops/generic/generic_new_kernel.cuh":
               "struct Sums {\n    long long sum;\n\n    __device__ __forceinline__ static bool "
               "tiled_fits(int v) {\n        return v > 0;\n    }\n};\n"}
        self.assertEqual(host_decision_functions(tracked(), new), {})

    def test_the_finder_sees_the_functions_of_the_listed_files(self):
        # the same finder, with the manifest ignored, must find each function named in the review of #649
        files = tracked()
        saved = list(PATHS)
        PATHS[:] = [p for p in saved if not p[0].endswith(".cu")]
        try:
            found = host_decision_functions(files)
        finally:
            PATHS[:] = saved
        # tiled_fits, tiled_supports, staged_fits and volta_hmma_takes moved to generic_routes.cpp,
        # vec_supported to ggml_mmq_host.cpp, volta_cutlass_workspace_bytes and
        # volta_cutlass_chunk_bytes to generic_volta_cutlass_sizes.cpp (#620): listed .cpp files,
        # which the finder does not scan, and the files they moved to are decision files by the
        # src/ops/generic/*.cpp glob. The listed device file that still defines some is found.
        self.assertIn("column_tile", found.get("src/ops/generic/ggml_mmq/ggml_mmq.cu", []))
        self.assertNotIn("src/ops/generic/generic_volta_cutlass.cu", found)
        for f in ["src/ops/generic/generic_routes.cpp", "src/ops/generic/ggml_mmq_host.cpp",
                  "src/ops/generic/generic_volta_cutlass_sizes.cpp"]:
            self.assertTrue(gg.decision_files([f], PATHS), f)

    def test_a_launcher_is_not_a_decision(self):
        new = {"src/ops/generic/generic_new_kernel.cu":
               "namespace ninferno {\nvoid launch_rmma_q4(int schedule, Epilogue e, const GemmArgs& args,\n"
               "                    cudaStream_t stream) {\n}\n}\n"}
        self.assertEqual(host_decision_functions(tracked(), new), {})


class Workflow(unittest.TestCase):
    """The workflow file is the only thing that wires the two scripts to the event: pin the wiring."""

    @classmethod
    def setUpClass(cls):
        raw = (ROOT / ".github/workflows/golden-gate.yml").read_text(encoding="utf-8")
        cls.text = "\n".join(l for l in raw.splitlines() if not l.lstrip().startswith("#"))

    def test_runs_on_pull_request_never_pull_request_target(self):
        self.assertRegex(self.text, r"(?m)^  pull_request:\s*$")
        self.assertNotIn("pull_request_target", self.text)
        self.assertRegex(self.text, r"(?m)^  contents: read\s*$")

    def test_full_history_so_the_merge_base_exists(self):
        self.assertRegex(self.text, r"fetch-depth:\s*0\b")

    def test_gate_gets_the_event_the_base_ref_and_the_manifest(self):
        run = re.search(r'python3 -B "\$gate/golden_gate.py"[^\n]*', self.text).group(0)
        for part in ('--base-ref "$BASE_REF"', '--event "$GITHUB_EVENT_PATH"', "--paths tools/audit/decision_paths.txt"):
            self.assertIn(part, run)
        self.assertIn("BASE_REF: ${{ github.base_ref }}", self.text)

    def test_scripts_come_from_the_base_branch_when_it_has_them(self):
        self.assertIn('gate="$RUNNER_TEMP/gate"', self.text)
        for name in ("golden_gate.py", "golden_diff.py"):
            self.assertIn(f'git show "origin/$BASE_REF:tools/audit/{name}" > "$RUNNER_TEMP/gate/{name}"', self.text)

    def test_the_gate_cannot_fail_open(self):
        self.assertNotIn("|| true", self.text)
        self.assertNotIn("continue-on-error", self.text)
        self.assertNotIn("if: always()", self.text)
        self.assertRegex(self.text, r'(?m)^\s*exit "\$rc"\s*$')  # the gate's own code is the step's code

    def test_exit_2_prints_a_hint(self):
        self.assertRegex(self.text, r'\[ "\$rc" -eq 2 \]')
        self.assertIn("::error::", self.text)
        self.assertIn("a PR of its own", self.text)

    def test_both_test_files_run(self):
        for name in ("tests/test_golden_gate.py", "tests/test_golden_diff.py"):
            self.assertRegex(self.text, r"python3 -B " + re.escape(name))


GOLDEN_BASE = ("# v100 gv100:80sm sm70\n"
               "q4 p0 store 256x2048 speed T=1..16 rmma.m1.n2.w4x1 ws=0\n"
               "q4 p0 store 256x2048 speed T=17..2048 tiled.128x128 ws=0\n")
GOLDEN_MOVED = GOLDEN_BASE.replace("T=17..2048 tiled.128x128", "T=17..2048 tiled.64x128")
GOLDEN_FILE = "tests/ops/linear/selector_golden/full/v100.txt"
MISSING = object()  # gate(tool=MISSING): the diff tool is not there


class EndToEnd(unittest.TestCase):
    """Both scripts run as processes, beside each other, over a small git repository (as in CI)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.repo, cls.scripts = root / "repo", root / "gate"
        cls.repo.mkdir()
        cls.scripts.mkdir()
        for name in ("golden_gate.py", "golden_diff.py"):
            (cls.scripts / name).write_text((ROOT / "tools/audit" / name).read_text(encoding="utf-8"), encoding="utf-8")
        cls.paths = root / "paths.txt"
        cls.paths.write_text("routes/**\n", encoding="utf-8")
        cls.git("init", "-q", "-b", "master")
        cls.git("config", "user.email", "t@example.com")
        cls.git("config", "user.name", "t")
        cls.git("config", "core.autocrlf", "false")
        cls.write({"routes/a.json": "{}\n", "README.md": "x\n", GOLDEN_FILE: GOLDEN_BASE})
        cls.git("add", "-A")
        cls.git("commit", "-q", "-m", "base")
        cls.git("update-ref", "refs/remotes/origin/master", "HEAD")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def git(cls, *args):
        return subprocess.run(["git", *args], cwd=cls.repo, check=True, capture_output=True, text=True).stdout

    @classmethod
    def write(cls, files):
        for rel, text in files.items():
            p = cls.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8", newline="\n")

    def gate(self, files, labels=(), tool=None, base="master", remove=()):
        """Commit `files` on a branch off origin/master, run golden_gate.py as a process: (rc, stdout, stderr)."""
        self.git("checkout", "-q", "-B", "pr", "refs/remotes/origin/master")
        self.write(files)
        for rel in remove:
            (self.repo / rel).unlink()
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "change")
        ev = Path(self.tmp.name) / "event.json"
        ev.write_text(json.dumps(event(*labels)), encoding="utf-8")
        tool_path = self.scripts / "golden_diff.py"
        original = tool_path.read_text(encoding="utf-8")
        if tool == MISSING:
            tool_path.unlink()
        elif tool is not None:
            tool_path.write_text(tool, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-B", str(self.scripts / "golden_gate.py"), "--base-ref", base,
                                "--event", str(ev), "--paths", str(self.paths), "--repo", str(self.repo)],
                               capture_output=True, text=True)
        finally:
            tool_path.write_text(original, encoding="utf-8")
        return p.returncode, p.stdout, p.stderr

    def test_decision_change_with_equal_goldens_is_refused_and_the_label_passes_it(self):
        rc, out, _ = self.gate({"routes/a.json": '{"x": 1}\n'})
        self.assertEqual(rc, 1, out)
        self.assertIn("goldens-equal", out)
        rc, out, _ = self.gate({"routes/a.json": '{"x": 1}\n'}, labels=["goldens-equal"])
        self.assertEqual(rc, 0, out)
        self.assertIn("claims", out)

    def test_moved_goldens_pass_without_the_label_and_show_the_summary(self):
        rc, out, _ = self.gate({"routes/a.json": '{"x": 1}\n', GOLDEN_FILE: GOLDEN_MOVED})
        self.assertEqual(rc, 0, out)
        self.assertIn("total: ", out)
        self.assertIn("tiled.64x128", out)

    def test_an_added_board_file_counts_as_moved(self):
        rc, out, _ = self.gate({"routes/a.json": '{"x": 1}\n',
                                "tests/ops/linear/selector_golden/full/v101.txt": GOLDEN_BASE})
        self.assertEqual(rc, 0, out)
        self.assertIn("1 board files added/removed", out)

    def test_a_meta_only_change_counts_as_moved(self):
        rc, out, _ = self.gate({"routes/a.json": '{"x": 1}\n',
                                GOLDEN_FILE: GOLDEN_BASE.replace("# v100 gv100:80sm sm70", "# v100 gv100:80sm sm71")})
        self.assertEqual(rc, 0, out)
        self.assertIn("1 meta changes", out)

    def test_a_removed_board_file_counts_as_moved(self):
        rc, out, _ = self.gate({"routes/a.json": '{"x": 1}\n'}, remove=[GOLDEN_FILE])
        self.assertEqual(rc, 0, out)
        self.assertIn("1 board files added/removed", out)

    def test_no_decision_file_changed_passes_without_running_the_diff(self):
        rc, out, _ = self.gate({"README.md": "y\n"}, tool="raise SystemExit('must not run')\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("nothing to check", out)

    def test_goldens_only_says_so(self):
        rc, out, _ = self.gate({GOLDEN_FILE: GOLDEN_MOVED})
        self.assertEqual(rc, 0, out)
        self.assertIn("reviewer reads the golden diff", out)

    def test_moe_plan_goldens_are_named_and_not_read(self):
        rc, out, _ = self.gate({"routes/a.json": '{"x": 1}\n', "tests/ops/moe_plan_golden/base/a.txt": "x\n"})
        self.assertEqual(rc, 1, out)  # selector goldens are equal: still refused
        self.assertIn("1 MoE plan golden file(s) changed; the gate does not read them", out)
        self.assertIn("MoE plan goldens are not read", out)

    def test_editing_the_gate_itself_is_called_out(self):
        rc, out, _ = self.gate({"tools/audit/golden_gate.py": "# edited\n"})
        self.assertIn("edits the gate itself", out)
        self.assertIn("tools/audit/golden_gate.py", out)

    def test_a_broken_diff_tool_is_exit_2_whatever_its_own_code(self):
        for name, tool in [("syntax error", "def broken(:\n"),
                           ("sys.exit with a message", "import sys\nsys.exit('boom')\n"),
                           ("empty file", ""),
                           ("uncaught exception", "raise RuntimeError('boom')\n"),
                           ("exit 0 with other output", "print('hello')\n")]:
            rc, out, err = self.gate({"routes/a.json": '{"x": 1}\n'}, tool=tool)
            self.assertEqual(rc, 2, f"{name}: {out}{err}")
        rc, _, _ = self.gate({"routes/a.json": '{"x": 1}\n'}, labels=["goldens-equal"], tool="def broken(:\n")
        self.assertEqual(rc, 2)  # the label does not help
        rc, _, _ = self.gate({"routes/a.json": '{"x": 1}\n'}, labels=["goldens-equal"], tool="print('hello')\n")
        self.assertEqual(rc, 2)  # nor does it make other output read as "goldens equal"

    def test_a_hung_diff_tool_is_exit_2(self):
        os.environ["NINFERNO_GOLDEN_DIFF_TIMEOUT"] = "2"
        try:
            rc, out, err = self.gate({"routes/a.json": '{"x": 1}\n'}, tool="import time\ntime.sleep(30)\n")
        finally:
            del os.environ["NINFERNO_GOLDEN_DIFF_TIMEOUT"]
        self.assertEqual(rc, 2, out + err)
        self.assertIn("longer than 2 s", err)

    def test_a_bad_timeout_value_is_exit_2_with_its_name(self):
        for raw in ("abc", "0", "-5", "inf", "nan"):
            os.environ["NINFERNO_GOLDEN_DIFF_TIMEOUT"] = raw
            try:
                rc, out, err = self.gate({"routes/a.json": '{"x": 1}\n'}, tool="print('hello')\n")
            finally:
                del os.environ["NINFERNO_GOLDEN_DIFF_TIMEOUT"]
            self.assertEqual(rc, 2, f"{raw!r}: {out}{err}")
            self.assertIn("NINFERNO_GOLDEN_DIFF_TIMEOUT", err)

    def test_a_missing_diff_tool_is_exit_2(self):
        rc, out, err = self.gate({"routes/a.json": '{"x": 1}\n'}, tool=MISSING)
        self.assertEqual(rc, 2, out + err)

    def test_an_unknown_base_ref_is_exit_2(self):
        rc, out, err = self.gate({"routes/a.json": '{"x": 1}\n'}, base="no-such-branch")
        self.assertEqual(rc, 2, out + err)


class ToolFailuresExitTwo(unittest.TestCase):
    """1 means "the gate refused", 0 "ok"; every tool failure is 2."""

    def gate(self, argv, **kw):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            return gg.main(argv, **kw), err.getvalue()

    def test_unreadable_event_and_manifest_and_git_failure(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "event.json"
            bad.write_text("{not json", encoding="utf-8")
            rc, _ = self.gate(["--base-ref", "master", "--event", str(bad)], changed_files=[])
            self.assertEqual(rc, 2)
            rc, _ = self.gate(["--base-ref", "master", "--event", str(Path(d) / "missing.json")], changed_files=[])
            self.assertEqual(rc, 2)
            rc, _ = self.gate(["--base-ref", "master", "--paths", str(Path(d) / "missing.txt")], changed_files=[])
            self.assertEqual(rc, 2)
            binary = Path(d) / "paths.txt"
            binary.write_bytes(b"\xff\xfe\x00")
            rc, _ = self.gate(["--base-ref", "master", "--paths", str(binary)], changed_files=[])
            self.assertEqual(rc, 2)
            rc, _ = self.gate(["--base-ref", "no-such-branch", "--repo", d], base_list="")  # git diff fails
            self.assertEqual(rc, 2)

    def test_bad_arguments_exit_2(self):
        with self.assertRaises(SystemExit) as cm:
            self.gate([])
        self.assertEqual(cm.exception.code, 2)

    def test_a_traceback_with_exit_1_is_a_tool_failure(self):
        rc, out, err, _ = run(["routes/gb202.json"], (1, "Traceback (most recent call last):\n  ...\nUnicodeDecodeError"))
        self.assertEqual(rc, 2)

    def test_an_unexpected_exception_exits_2(self):
        orig = gg.main

        def boom(*a, **k):
            raise RuntimeError("boom")

        gg.main = boom
        try:
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(gg.run(), 2)
        finally:
            gg.main = orig
        self.assertIn("boom", err.getvalue())

    def test_golden_diff_tool_failures_exit_2(self):
        import golden_diff as gd
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a" / "full", Path(d) / "b" / "full"
            a.mkdir(parents=True)
            b.mkdir(parents=True)
            (a / "x.txt").write_bytes(b"\xff\xfe\xfd")
            (b / "x.txt").write_bytes(b"\xff\xfe\xfd")
            for argv in ([str(Path(d) / "a"), str(Path(d) / "b")], [str(Path(d) / "nope"), str(Path(d) / "b")]):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    self.assertEqual(gd.main(argv + ["--fail-on-change"]), 2, argv)
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(gd.main(["--range", "a...b", "--repo", str(Path(d) / "no-repo")]), 2)


# The reverse check asks of the files that read the selector's own headers: is this source part of
# the decision? Consumers of a route (model programs, per-op dispatch and plan files, kernels, the
# engine) read a decision, they do not move the selector goldens; they are out of its scope.
REVERSE_HEADERS = {
    "src/ops/generic/selector_facts.h", "src/ops/generic/route_query.h", "src/ops/generic/route_table.h",
    "include/ninferno/ops/route_table.h", "src/ops/generic/route_cost_constants.h",
    "src/ops/generic/generic_select_internal.h", "src/ops/generic/format_traits.h",
    "src/ops/generic/format_rules.h",
    "src/ops/generic/generic_gemm.h", "src/ops/route_pins.h", "src/core/mmq_columns.h",
    "src/core/board_registry.h", "src/core/cost_constants.h", "src/core/machine_facts.h",
    "src/ops/generic/generic_gemm_internal.h", "src/ops/generic/ggml_mmq/ggml_mmq.h",
}
REVERSE_SCOPE = [gg.glob_to_regex(g) for g in ("src/**/*.cpp", "src/**/*.cu")]


def reverse_includers(files):
    """In-scope sources that include one of REVERSE_HEADERS (by path tail)."""
    tails = {}
    for h in REVERSE_HEADERS:
        tails[h.split("/", 1)[1]] = h
        tails[Path(h).name] = h
    out = set()
    for f in files:
        if not any(rx.match(f) for rx in REVERSE_SCOPE):
            continue
        text = (ROOT / f).read_text(encoding="utf-8", errors="replace")
        for name in INCLUDE.findall(text):
            h = tails.get(name)
            if h and (name != Path(h).name or Path(f).parent == Path(h).parent):
                out.add(f)
    return out


class Reverse(unittest.TestCase):
    def test_sources_including_a_listed_header_are_listed_or_not_deciding(self):
        files = tracked()
        # device files of the generic directory are judged by function (HostFunctions), not by include
        missing = sorted(f for f in reverse_includers(files)
                         if f not in NOT_DECIDING and not gg.decision_files([f], PATHS)
                         and not (f.endswith(".cu") and HOST_FN_SCOPE.match(f)))
        self.assertEqual(missing, [], "list them in decision_paths.txt, or in NOT_DECIDING with a reason")


class Labels(unittest.TestCase):
    def test_changed_files_use_nul_separated_no_rename_listing(self):
        calls = []

        def fake_git(args, cwd):
            calls.append(args)
            return "a b.json\0old.h\0"

        orig = gg.git
        gg.git = fake_git
        try:
            out = io.StringIO()
            with redirect_stdout(out):
                rc = gg.main(["--base-ref", "master", "--paths", str(gg.PATHS_FILE)],
                             run_diff=lambda rng: (0, "no golden changes"))
        finally:
            gg.git = orig
        diff = next(c for c in calls if c[0] == "diff")
        self.assertIn("-z", diff)
        self.assertIn("--no-renames", diff)
        self.assertEqual(rc, 0)  # neither "a b.json" nor "old.h" is on the list

    def test_base_list_is_unioned_so_a_dropped_line_does_not_escape(self):
        head_without = gg.load_patterns("# nothing\n")
        self.assertEqual(gg.decision_files(["routes/x.json"], head_without), [])
        base = gg.base_patterns("master", ".", text="routes/**\n")
        self.assertEqual(gg.decision_files(["routes/x.json"], head_without + base), ["routes/x.json"])
        with tempfile.TemporaryDirectory() as d:
            paths = Path(d) / "paths.txt"
            paths.write_text("# empty head list\n", encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc = gg.main(["--base-ref", "master", "--paths", str(paths)],
                             run_diff=lambda rng: (0, "no golden changes"),
                             changed_files=["routes/x.json"], base_list="routes/**\n")
        self.assertEqual(rc, 1)  # still gated, no label

    def test_missing_base_list_is_empty(self):
        orig = gg.git

        def boom(args, cwd):
            raise gg.subprocess.CalledProcessError(128, "git")

        gg.git = boom
        try:
            self.assertEqual(gg.base_patterns("master", "."), [])
        finally:
            gg.git = orig

    def test_path_with_space_still_matches(self):
        self.assertEqual(gg.decision_files(["routes/a b.json"], PATHS), ["routes/a b.json"])

    def test_labels(self):
        self.assertEqual(gg.labels_of(event("a", "goldens-equal")), {"a", "goldens-equal"})
        self.assertEqual(gg.labels_of({}), set())
        self.assertEqual(gg.labels_of({"pull_request": {"labels": None}}), set())


class Gate(unittest.TestCase):
    def test_no_decision_path_skips_diff(self):
        rc, out, _, calls = run(["README.md"], None)
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [])

    def test_goldens_changed_passes_and_prints_summary(self):
        rc, out, _, calls = run(["routes/gb202.json"], (1, "SUMMARY-LINE\ntotal: 3 decisions changed"))
        self.assertEqual(rc, 0)
        self.assertIn("SUMMARY-LINE", out)
        self.assertEqual(calls, ["origin/master...HEAD"])

    def test_equal_without_label_fails(self):
        rc, out, _, _ = run(["routes/gb202.json"], (0, "no golden changes"))
        self.assertEqual(rc, 1)
        self.assertIn("goldens-equal", out)

    def test_a_moved_decision_atlas_counts_as_a_golden_change(self):
        rc, out, _, _ = run(["routes/gb202.json", "tests/data/decision_atlas/base.txt"],
                            (0, "no golden changes"))
        self.assertEqual(rc, 0, out)
        self.assertIn("decision atlas", out)

    def test_equal_with_label_passes_and_prints_claim(self):
        rc, out, _, _ = run(["routes/gb202.json"], (0, "no golden changes"), labels=["goldens-equal"])
        self.assertEqual(rc, 0)
        self.assertIn("claims", out)

    def test_other_label_does_not_help(self):
        rc, _, _, _ = run(["routes/gb202.json"], (0, "no golden changes"), labels=["enhancement"])
        self.assertEqual(rc, 1)

    def test_golden_diff_failure_is_an_error(self):
        rc, _, err, _ = run(["routes/gb202.json"], (2, "bad golden"))
        self.assertEqual(rc, 2)
        self.assertIn("failed", err)


if __name__ == "__main__":
    unittest.main()
