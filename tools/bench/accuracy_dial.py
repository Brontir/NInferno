#!/usr/bin/env python3
"""The accuracy dial (#1482): the numerics knobs' KLD and the long-context needles of one model on
one card, against the baselines this script wrote (tests/data/accuracy_dial_baselines.json).

Every knob that changes numerics (KV codec, recurrent state, activations, the speculative verify
width) is scored with ninferno-perplexity against the exact reference of the same run (bf16 KV,
f32 state, exact activations; top-64 per position; context 4096, stride 2048) on a fixed slice of
the perplexity corpus: the first 1/8 of the characters of each `quick` stream (four domains, about
32K scored tokens with the Qwen 3.5 tokenizer). The NIAH fixtures of examples/cli (three records and
a decoy, #1497) are sent to ninferno-serve at the default start and at the UI's exact preset; the
answer must be the manifest's oracle line.

The rule (the 2026-12-09 dial on an RTX 4070 Ti: an arm against itself is bit-identical at one
request under exact and fast, so the only noise is a change of build; six weeks of builds, two cards
and an IQ3_XXS -> IQ2_XXS transfer moved the KV and activation terms within 0.88-1.12x):
  - the reference: its scored tokens equal the cell's, its mean NLL within 2e-4 nats of the cell's
    (A-A gives 0; a change that degrades exact and fast together moves it), its prefill signature
    the cell's; a kernel change that legitimately moves the exact numerics re-baselines;
  - the exact reference scored twice must be bit-identical: KLD 0, top-1 100 %, the same mean NLL;
  - an arm fails above 1.25 x or below 0.8 x (= 1 / 1.25) its baseline mean KLD (build drift
    measured 0.88-1.12x; a knob that partly stopped applying lowers its KLD), 0.3 points below its
    baseline top-1, on a position count that is not the cell's, on a non-finite value, and when it
    equals the reference (KLD 0 or top-1 100 %: the knob did not apply);
  - arms whose results are bit-identical to each other must be the cell's identical pairs (on
    K-quant weights `fast` takes the int8 path, so act_fast == act_int8 there); a pair that appears
    or disappears fails: a knob stopped applying or a path split;
  - every needle returns its oracle line; a start that does not come up fails; a fixture the start
    cannot hold (its /props n_ctx below the fixture's prompt and answer) passes only where the cell
    says SKIP too. A start sizes its own context from the free memory, so the card must be idle: the
    needles fail when less memory is free than when the cell was written (less 256 MiB) or a start
    sizes less than 0.9 x the cell's context (identical idle starts differ by one ladder rung,
    0.958); writing a cell refuses a card with more than 512 MiB in use.

A cell is one artifact (its name) on one card (its name); its key is "<artifact>@<card>". The run
fails when the artifact named does not exist, has no cell for this card, or its corpus slice, token
counts or prefill signature are not the cell's, or no GPU answers; it skips (exit 77) only when no
artifact is named (no --artifact, the environment variable unset). A change that moves a baseline on
purpose (a new prefill path, a numerics change, a re-converted artifact) reruns `--write-baseline`
on the cell's card, which runs the nightly set and rewrites the cell (the engine sources' commit,
the card and the prefill signature with it), and says why in the commit; only this script writes
the file.

Sets: `gate` (merge gate, about 7 min for Qwen3.5-9B Q4_K_M on an RTX 4070 Ti) and `nightly` (the
gate plus the rest). Several artifacts (joined by the path separator: ':' on Linux) are each
judged; one failure fails the run.

Exit: 0 pass, 1 fail, 77 skipped (no artifact named), 2 tool error.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "eval/corpora/perplexity-1m/manifest.json"
EXAMPLES = ROOT / "examples/cli"
BASELINES = ROOT / "tests/data/accuracy_dial_baselines.json"
SKIP = 77

SLICE_FRACTION = 8  # the first 1/8 of the characters of each quick stream
CONTEXT, STRIDE = 4096, 2048
TOP_K = 64
KLD_FAIL_RATIO = 1.25
KLD_LOW_RATIO = 0.8  # 1 / KLD_FAIL_RATIO
TOP1_FAIL_POINTS = 0.3
NLL_TOLERANCE = 2e-4  # nats; the exact reference is bit-stable on one card and build (A-A: 0)
IDLE_USED_MIB = 512  # writing a cell needs an idle card
FREE_MARGIN_MIB = 256  # less free memory than the cell's start had, beyond this, fails
# A start's own context moves by a ladder rung (2^(-1/16) = 0.958) between identical idle starts
# (the 9B's default start sized 220416 and then 230144 tokens on an idle RTX 4070 Ti): a start
# fails only below 0.9 x the cell's context, two rungs.
CONTEXT_TOLERANCE = 0.9
START_SECONDS = 900

REFERENCE = ("bf16", "f32", "exact")
# name, set, kv, state, activations, step tokens (0: prefill calls). Every arm is scored against
# the exact reference; "ref_repeat" is the reference itself again (bit-identity).
ARMS = (
    ("ref_repeat", "gate", "bf16", "f32", "exact", 0),
    ("kv_int8", "gate", "int8", "f32", "exact", 0),
    ("kv_fp8", "gate", "fp8", "f32", "exact", 0),
    ("act_fast", "gate", "bf16", "f32", "fast", 0),
    ("state_f16_fast", "gate", "bf16", "f16", "fast", 0),
    # The default start's numerics on Ada for the Qwen 3.5 / 3.6 cells (KV int8, state f16, fast),
    # as prefill calls and as 8-token speculative verify calls.
    ("kv_int8_state_f16_fast", "gate", "int8", "f16", "fast", 0),
    ("verify8_kv_int8_state_f16_fast", "gate", "int8", "f16", "fast", 8),
    ("kv_k8v4", "nightly", "k8v4", "f32", "exact", 0),
    ("kv_nvfp4", "nightly", "nvfp4", "f32", "exact", 0),
    ("act_int8", "nightly", "bf16", "f32", "int8", 0),
    ("state_bf16_fast", "nightly", "bf16", "bf16", "fast", 0),
)
# name, set, serve flags beyond the shared ones, fixtures. Without --max-context the start sizes
# its own context (the product's default); a fixture longer than it skips.
NEEDLES = (
    ("default_start", "gate", (), ("long_niah_8k", "long_niah_64k")),
    ("exact_preset", "gate", ("--kv-dtype", "bf16", "--activations", "exact"),
     ("long_niah_8k", "long_niah_64k")),
    # The default numerics at 128K: a context the default start's speculation does not leave room
    # for on a 12 GB card, so plain decode with the context asked for.
    ("plain_128k", "nightly", ("--spec", "none", "--max-context", "131072"), ("long_niah_128k",)),
)
SETS = {"gate": ("gate",), "nightly": ("gate", "nightly")}

# Compute capability -> the generation names the choice tables use (recorded beside the card).
GENERATIONS = (((7, 0), (7, 4), "volta"), ((7, 5), (7, 9), "turing"), ((8, 0), (8, 0), "ga100"),
               ((8, 1), (8, 8), "ga10x"), ((8, 9), (8, 9), "ada"), ((9, 0), (9, 9), "hopper"),
               ((10, 0), (11, 9), "gb100"), ((12, 0), (12, 0), "gb20x"), ((12, 1), (12, 9), "gb10"))

# The server is only ever reached on 127.0.0.1: never through a proxy the environment names.
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ToolError(RuntimeError):
    pass


def _terminate(signum: int, _frame: Any) -> None:
    # ctest's timeout sends SIGTERM: leave through the finally blocks, which stop a running server.
    raise SystemExit(128 + signum)


def card(device: int) -> dict[str, str]:
    """The card's name, compute capability and generation, from nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(device), "--query-gpu=name,compute_cap",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             check=True, timeout=60).stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError) as error:
        raise ToolError(f"no GPU {device}: {error}") from error
    name, cc = (part.strip() for part in out.rsplit(",", 1))
    major, minor = (int(x) for x in cc.split("."))
    generation = next((g for lo, hi, g in GENERATIONS if lo <= (major, minor) <= hi),
                      f"sm{major}{minor}")
    return {"name": name, "compute_capability": cc, "generation": generation}


def cell_key(artifact_name: str, card_name: str) -> str:
    return f"{artifact_name}@{card_name}"


def corpus_slice(work: Path) -> tuple[Path, str]:
    """The slice manifest under work/slice and the SHA-256 over its streams (id, length, text)."""
    manifest = json.loads(CORPUS.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["streams"]}
    out = work / "slice"
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    streams = []
    for stream_id in manifest["modes"]["quick"]:
        stream = by_id[stream_id]
        text = (CORPUS.parent / stream["path"]).read_text(encoding="utf-8")
        data = text[: len(text) // SLICE_FRACTION].encode("utf-8")
        (out / f"{stream_id}.txt").write_bytes(data)
        digest.update(f"{stream_id}\0{len(data)}\0".encode("utf-8") + data)
        streams.append({"id": stream_id, "domain": stream["domain"], "path": f"{stream_id}.txt"})
    ids = [s["id"] for s in streams]
    (out / "manifest.json").write_text(json.dumps(
        {"corpus_id": f"{manifest['corpus_id']}-slice{SLICE_FRACTION}", "streams": streams,
         "modes": {"quick": ids, "full": ids}}, indent=1), encoding="utf-8")
    return out / "manifest.json", digest.hexdigest()


def score(bin_dir: Path, artifact: Path, corpus: Path, work: Path, name: str, kv: str, state: str,
          activations: str, step: int, kld: list[str], device: int) -> dict[str, Any]:
    out = work / name
    shutil.rmtree(out, ignore_errors=True)
    command = [str(bin_dir / "ninferno-perplexity"), str(artifact), "--corpus", str(corpus),
               "--quick", "--context", str(CONTEXT), "--stride", str(STRIDE), "--device",
               str(device), "--kv-dtype", kv, "--state-dtype", state, "--activations",
               activations, "--output", str(out), *kld]
    if step:
        command += ["--step-tokens", str(step)]
    started = time.monotonic()
    log = work / f"{name}.log"
    with log.open("w") as stream:
        rc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=stream,
                            stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise ToolError(f"{name}: ninferno-perplexity exit {rc}; see {log}")
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    result = {"seconds": round(time.monotonic() - started, 1),
              "mean_nll": report["overall"]["mean_nll"],
              "scored_tokens": report["overall"]["scored_tokens"],
              "artifact": report["artifact"]["name"],
              "prefill_signature": report["artifact"]["prefill_signature"]}
    if "kld" in report:
        k = report["kld"]["overall"]
        result.update({"kld_mean": k["mean_kld"], "kld_p99": k["p99_kld"],
                       "top1": k["top1_agreement"], "positions": k["positions"]})
    return result


def start_server(command: list[str], log: Path) -> tuple[subprocess.Popen | None, int, str]:
    """(server, port, why): a server answering /health, or None and why it did not come up. A
    port another process took between the probe and the bind is retried on a new one."""
    why = ""
    for _ in range(3):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with log.open("w") as stream:
            server = subprocess.Popen([*command, "--port", str(port)], stdin=subprocess.DEVNULL,
                                      stdout=stream, stderr=subprocess.STDOUT)
        up = False
        try:
            deadline = time.monotonic() + START_SECONDS
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    HTTP.open(f"http://127.0.0.1:{port}/health", timeout=3).close()
                    up = True
                    return server, port, ""
                except (urllib.error.URLError, OSError):
                    time.sleep(2)
            if server.poll() is None:
                return None, 0, f"no answer on /health within {START_SECONDS} s (see {log.name})"
        finally:
            if not up:  # an interrupt, a timeout or an HTTP error never leaves the server behind
                stop_server(server)
        why = f"the start exited {server.returncode} (see {log.name})"
        # Only the serve's own bind failure (operational_log: "cannot bind HOST:PORT") is retried.
        if "cannot bind" not in log.read_text(errors="replace"):
            return None, 0, why
    return None, 0, why + ": three ports taken between the probe and the bind"


def stop_server(server: subprocess.Popen) -> None:
    if server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def gpu_memory(device: int) -> tuple[int, int]:
    """(used, free) MiB of the card, from nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(device), "--query-gpu=memory.used,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             check=True, timeout=60).stdout.strip().splitlines()[0]
        used, free = (int(x) for x in out.split(","))
    except (OSError, subprocess.SubprocessError, IndexError, ValueError) as error:
        raise ToolError(f"nvidia-smi memory query on GPU {device}: {error}") from error
    return used, free


def needle_run(bin_dir: Path, artifact: Path, work: Path, name: str, flags: tuple[str, ...],
               fixtures: tuple[str, ...], device: int) -> tuple[int | None, dict[str, Any]]:
    """(the start's context, each fixture's PASS / FAIL / SKIP (the start cannot hold it)) at one
    serve start; a start that does not come up fails every fixture."""
    manifest = json.loads((EXAMPLES / "manifest.json").read_text(encoding="utf-8"))
    cases = {c["name"]: c for c in manifest["cases"]}
    log = work / f"needle_{name}.log"
    command = [str(bin_dir / "ninferno-serve"), str(artifact), "--host", "127.0.0.1", "--device",
               str(device), "--max-concurrency", "1", "--no-thinking", "--greedy", *flags]
    server, port, why = start_server(command, log)
    if server is None:
        return None, {f: {"verdict": "FAIL", "why": why} for f in fixtures}
    results: dict[str, Any] = {}
    try:
        try:  # the context the start sized for itself (llama.cpp's /props n_ctx)
            with HTTP.open(f"http://127.0.0.1:{port}/props", timeout=30) as response:
                context = json.loads(response.read())["n_ctx"]
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            context = None
        for fixture in fixtures:
            need = cases[fixture]["prompt_tokens"] + cases[fixture]["max_new"]
            if context is not None and context < need:
                results[fixture] = {"verdict": "SKIP",
                                    "why": f"the start holds {context} tokens, the fixture needs {need}"}
                continue
            messages = json.loads((EXAMPLES / cases[fixture]["messages"]).read_text("utf-8"))
            oracle = cases[fixture]["oracle"]["stdout"]
            body = {"model": "m", "messages": messages, "temperature": 0,
                    "max_tokens": cases[fixture]["max_new"]}
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            try:
                with HTTP.open(request, timeout=3600) as response:
                    out = json.loads(response.read())
            except urllib.error.HTTPError as error:
                text = error.read()[:300].decode("utf-8", "replace")
                verdict = "SKIP" if "context_length_exceeded" in text else "FAIL"
                results[fixture] = {"verdict": verdict, "why": f"HTTP {error.code}: {text}"}
                continue
            except (urllib.error.URLError, OSError) as error:
                results[fixture] = {"verdict": "FAIL", "why": f"no answer: {error}"}
                continue
            answer = (out["choices"][0]["message"].get("content") or "").strip()
            results[fixture] = {"verdict": "PASS" if answer == oracle else "FAIL",
                                "answer": answer[:200],
                                "prompt_tokens": out.get("usage", {}).get("prompt_tokens")}
    finally:
        stop_server(server)
    return context, results


def judge(name: str, measured: dict[str, Any], baseline: dict[str, Any] | None,
          reference: dict[str, Any] | None = None) -> tuple[str, str]:
    """(PASS | FAIL, why) of one scored arm."""
    kld, top1 = measured["kld_mean"], measured["top1"]
    values = (kld, top1, measured.get("kld_p99", 0.0), measured.get("mean_nll", 0.0))
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return "FAIL", f"a non-finite result: KLD {kld}, top-1 {top1}"
    if name == "ref_repeat":
        same_nll = reference is None or measured["mean_nll"] == reference["mean_nll"]
        if kld == 0 and top1 == 1 and same_nll:
            return "PASS", "bit-identical"
        return "FAIL", (f"the exact reference is not reproducible: KLD {kld:.3g}, top-1 "
                        f"{100 * top1:.3f} %, mean NLL {measured['mean_nll']!r} against "
                        f"{(reference or {}).get('mean_nll')!r}")
    if kld == 0 or top1 == 1:
        return "FAIL", f"identical to the reference (KLD {kld:.3g}, top-1 {100 * top1:.3f} %): the knob did not apply"
    if baseline is None:
        return "FAIL", "no baseline for this arm (rewrite the cell with --write-baseline)"
    if measured.get("positions") != baseline["positions"]:
        return "FAIL", f"{measured.get('positions')} positions, the cell has {baseline['positions']}"
    ratio = kld / baseline["kld_mean"]
    drop = 100 * (baseline["top1"] - top1)
    why = (f"KLD {kld:.6f} = {ratio:.3f} x baseline {baseline['kld_mean']:.6f}, top-1 "
           f"{100 * top1:.2f} % ({-drop:+.2f} pt)")
    if ratio > KLD_FAIL_RATIO or drop > TOP1_FAIL_POINTS:
        return "FAIL", why
    if ratio < KLD_LOW_RATIO:
        return "FAIL", why + ": below 0.8 x, the knob applies less than it did (or re-baseline a meant change)"
    return "PASS", why


def judge_needle(measured: str, baseline: str | None) -> tuple[str, str]:
    """A fixture's verdict against the cell's: SKIP passes only where the cell skipped too."""
    if baseline is None:
        return "FAIL", "no baseline for this needle (rewrite the cell with --write-baseline)"
    if measured == "SKIP":
        return ("PASS", "skipped, as in the cell") if baseline == "SKIP" else (
            "FAIL", f"skipped, the cell says {baseline}")
    return measured, ""


def identical_pairs(arms: dict[str, dict[str, Any]]) -> list[list[str]]:
    """Pairs of arms whose results are bit-identical (sorted)."""
    names = sorted(arms)
    key = {n: (arms[n]["kld_mean"], arms[n]["kld_p99"], arms[n]["top1"]) for n in names}
    return [[a, b] for i, a in enumerate(names) for b in names[i + 1:] if key[a] == key[b]]


# What the engine's numerics are built from: the last commit that touched one of these, the build
# the cell measured (a branch that changes only tools or tests keeps its master's commit).
ENGINE_PATHS = ("src", "include", "apps", "cmake", "CMakeLists.txt", "routes", "third_party")


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--",
                              *ENGINE_PATHS], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--",
                                *ENGINE_PATHS], capture_output=True, text=True,
                               check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "") if sha else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load_baselines() -> dict[str, Any]:
    if BASELINES.exists():
        return json.loads(BASELINES.read_text(encoding="utf-8"))
    return {"schema": 3, "written_by": "tools/bench/accuracy_dial.py --write-baseline",
            "cells": {}}


def run(args: argparse.Namespace) -> int:
    """Each artifact named, in turn, each judged even when another errs: fail if one fails; skip
    only when none is named. Once one is named, a GPU or driver error fails."""
    paths = [p for p in (args.artifact or "").split(os.pathsep) if p]
    if not paths:
        print(f"SKIP: no artifact named ({args.artifact_env} unset, no --artifact)")
        return SKIP
    codes = []
    gpu = None
    for index, path in enumerate(paths):
        if not Path(path).is_file():
            print(f"FAIL: {path} is named but is not a file")
            codes.append(1)
            continue
        sub = argparse.Namespace(**vars(args))
        sub.work = str(Path(args.work) / str(index)) if len(paths) > 1 else args.work
        try:
            gpu = gpu or card(args.device)
            codes.append(run_one(sub, Path(path), gpu))
        except (ToolError, KeyError, ValueError, OSError) as error:
            print(f"FAIL {path}: {type(error).__name__}: {error}")
            codes.append(2 if isinstance(error, ToolError) else 1)
    failed = [p for p, c in zip(paths, codes) if c != 0]
    if failed:
        print(f"FAIL: {len(failed)} of {len(paths)} artifacts: {', '.join(failed)}")
        return max(codes)
    return 0


def run_one(args: argparse.Namespace, artifact: Path, gpu: dict[str, str]) -> int:
    baselines = load_baselines()
    stem = artifact.name.removesuffix(".ninferno")
    key = cell_key(stem, gpu["name"])
    cell = baselines["cells"].get(key)
    if cell is None and not args.write_baseline:
        print(f"FAIL: no baseline cell {key} in {BASELINES.relative_to(ROOT).as_posix()}; "
              "write one on this card with --write-baseline")
        return 1
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    corpus, corpus_sha = corpus_slice(work)
    if cell is not None and not args.write_baseline and cell["corpus_slice_sha256"] != corpus_sha:
        print(f"FAIL {key}: the corpus slice is not the cell's; rewrite it with --write-baseline")
        return 1
    sets = SETS["nightly" if args.write_baseline else args.set]
    print(f"cell {key} ({gpu['generation']}, cc {gpu['compute_capability']}), engine commit {git_commit()}")

    verdicts: list[str] = []

    def report(verdict: str, what: str, why: str) -> None:
        verdicts.append(verdict)
        print(f"  {verdict} {what}: {why}")

    (work / "ref.kld").unlink(missing_ok=True)  # never score against an older run's reference
    ref = score(args.bin, artifact, corpus, work, "ref", *REFERENCE, 0,
                ["--kld-out", str(work / "ref.kld"), "--kld-top-k", str(TOP_K)], args.device)
    print(f"  ref: mean NLL {ref['mean_nll']:.6f} over {ref['scored_tokens']} tokens, "
          f"signature {ref['prefill_signature'][:12]} ({ref['seconds']} s)")
    if ref["artifact"] != stem:
        report("FAIL", "artifact", f"the file is named {stem} but holds {ref['artifact']}")
    if cell is not None and not args.write_baseline:
        base = cell["reference"]
        if ref["scored_tokens"] != base["scored_tokens"]:
            report("FAIL", "reference tokens",
                   f"{ref['scored_tokens']} scored, the cell has {base['scored_tokens']}")
        gap = ref["mean_nll"] - base["mean_nll"]
        report("FAIL" if abs(gap) > NLL_TOLERANCE else "PASS", "reference NLL",
               f"{ref['mean_nll']:.6f}, the cell's {base['mean_nll']:.6f} ({gap:+.6f}, "
               f"tolerance {NLL_TOLERANCE})")
        if ref["prefill_signature"] != cell["prefill_signature"]:
            report("FAIL", "prefill signature",
                   f"{ref['prefill_signature'][:12]} is not the cell's "
                   f"{cell['prefill_signature'][:12]}: a change of the prefill path. If it is meant, "
                   "rerun --write-baseline on this card and commit why")

    arms: dict[str, Any] = {}
    for name, which, kv, state, activations, step in ARMS:
        if which not in sets:
            continue
        measured = score(args.bin, artifact, corpus, work, name, kv, state, activations, step,
                         ["--kld", str(work / "ref.kld")], args.device)
        arms[name] = measured
        # Writing, an arm is its own baseline: the finite, not-the-reference checks still apply.
        baseline = measured if args.write_baseline else (cell or {}).get("arms", {}).get(name)
        verdict, why = judge(name, measured, baseline, ref)
        if args.write_baseline and verdict == "PASS" and name != "ref_repeat":
            why = (f"KLD {measured['kld_mean']:.6f} p99 {measured['kld_p99']:.5f} "
                   f"top-1 {100 * measured['top1']:.2f} %")
        report(verdict, name, f"{why} ({measured['seconds']} s)")

    pairs = identical_pairs({n: m for n, m in arms.items() if n != "ref_repeat"})
    if not args.write_baseline and cell is not None:
        expected = [p for p in cell.get("identical_arms", []) if p[0] in arms and p[1] in arms]
        for pair in pairs:
            if pair not in expected:
                report("FAIL", f"{pair[0]} == {pair[1]}",
                       "bit-identical now, not in the cell: a knob stopped applying")
        for pair in expected:
            if pair not in pairs:
                report("FAIL", f"{pair[0]} == {pair[1]}",
                       "bit-identical in the cell, not now: a path split (rewrite the cell if meant)")
    for pair in pairs:
        print(f"  note: {pair[0]} and {pair[1]} are bit-identical")

    # A start sizes its context from the free memory: the needles need the card as idle as when
    # the cell was written (a busy card would turn a PASS into a SKIP, or record one for good).
    used, free = gpu_memory(args.device)
    if args.write_baseline and used > IDLE_USED_MIB:
        report("FAIL", "idle card", f"{used} MiB in use (another process?): a cell is written on "
               f"an idle card (at most {IDLE_USED_MIB} MiB)")
    elif not args.write_baseline and cell is not None and free < cell["free_mib"] - FREE_MARGIN_MIB:
        report("FAIL", "idle card", f"{free} MiB free, the cell was written with {cell['free_mib']}: "
               "another process holds the card, the needle starts would size other contexts")
    needles: dict[str, Any] = {}
    for name, which, flags, fixtures in NEEDLES:
        if which not in sets:
            continue
        context, results = needle_run(args.bin, artifact, work, name, flags, fixtures, args.device)
        needles[name] = {"context": context, "fixtures": results}
        expected = (cell or {}).get("needles", {}).get(name, {})
        if context is None:
            report("FAIL", f"needle {name} context", "the start did not report its context (/props)")
        elif not args.write_baseline and context < CONTEXT_TOLERANCE * expected.get("context", 0):
            report("FAIL", f"needle {name} context",
                   f"the start sized {context} tokens, below 0.9 x the cell's {expected.get('context')}: "
                   "less free memory or another plan (re-baseline if the plan change is meant)")
        for fixture, result in results.items():
            shown = result.get("answer", result.get("why", ""))
            if args.write_baseline:
                report(result["verdict"] if result["verdict"] != "SKIP" else "PASS",
                       f"needle {name} {fixture}", f"{result['verdict']} at {context} {shown!r}")
                continue
            verdict, why = judge_needle(result["verdict"], expected.get("fixtures", {}).get(fixture))
            report(verdict, f"needle {name} {fixture}", f"{why} {shown!r}".strip())

    failed = verdicts.count("FAIL")
    if args.write_baseline:
        if failed:
            print(f"FAIL {key}: {failed} checks failed; no baseline written")
            return 1
        baselines = load_baselines()  # another cell may have been written meanwhile
        baselines["schema"] = 3
        baselines["cells"][key] = {
            "commit": git_commit(),  # the engine sources' last commit
            "written": datetime.date.today().isoformat(),
            "card": {"name": gpu["name"], "compute_capability": gpu["compute_capability"],
                     "generation": gpu["generation"]},
            "artifact": ref["artifact"],
            "prefill_signature": ref["prefill_signature"],
            "corpus_slice": f"{CORPUS.relative_to(ROOT).as_posix()}, quick streams, first "
                            f"1/{SLICE_FRACTION} of the characters, context {CONTEXT}, stride {STRIDE}",
            "corpus_slice_sha256": corpus_sha,
            "reference": {"kv": REFERENCE[0], "state": REFERENCE[1], "activations": REFERENCE[2],
                          "mean_nll": ref["mean_nll"], "scored_tokens": ref["scored_tokens"]},
            "arms": {name: {k: m[k] for k in ("kld_mean", "kld_p99", "top1", "positions")}
                     for name, m in arms.items() if name != "ref_repeat"},
            "identical_arms": pairs,
            "free_mib": free,
            "needles": {name: {"context": n["context"],
                               "fixtures": {f: r["verdict"] for f, r in n["fixtures"].items()}}
                        for name, n in needles.items()},
        }
        baselines["cells"] = dict(sorted(baselines["cells"].items()))
        BASELINES.write_text(json.dumps(baselines, indent=2) + "\n", encoding="utf-8")
        print(f"wrote cell {key} to {BASELINES.relative_to(ROOT).as_posix()}")
        return 0
    print(f"{'FAIL' if failed else 'PASS'} {key}: {len(verdicts)} checks, {failed} failed")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", type=Path, required=True,
                        help="directory holding ninferno-perplexity and ninferno-serve")
    parser.add_argument("--artifact", help="the .ninferno to measure (several: joined by the "
                        "path separator, ':' on Linux, each its own cell)")
    parser.add_argument("--artifact-env", default="NINFERNO_TEST_ACCURACY_ARTIFACT",
                        help="environment variable naming the artifact when --artifact is absent")
    parser.add_argument("--set", choices=sorted(SETS), default="gate")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--work", default="accuracy_dial", help="scratch directory")
    parser.add_argument("--write-baseline", action="store_true",
                        help="run the nightly set and write this artifact and card's cell")
    args = parser.parse_args(argv)
    if args.artifact is None:
        args.artifact = os.environ.get(args.artifact_env) or None
    signal.signal(signal.SIGTERM, _terminate)
    try:
        return run(args)
    except ToolError as error:
        print(f"ERROR: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
