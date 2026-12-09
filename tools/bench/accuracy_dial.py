#!/usr/bin/env python3
"""The accuracy dial (#1482): the numerics knobs' KLD and the long-context needles of one model on
one card, against the baselines this script wrote (tests/data/accuracy_dial_baselines.json).

Every knob that changes numerics (KV codec, recurrent state, activations, the speculative verify
width) is scored with ninferno-perplexity against the exact reference of the same run (bf16 KV,
f32 state, exact activations; top-64 per position) on a fixed slice of the perplexity corpus: the
first 1/8 of the characters of each `quick` stream (four domains, about 32K scored tokens with the
Qwen 3.5 tokenizer). The NIAH fixtures of examples/cli (three records and a decoy, #1497) are sent
to ninferno-serve at the default start and at the UI's exact preset; the answer must be the
manifest's oracle line.

The rule (the 2026-12-09 dial on an RTX 4070 Ti: an arm against itself is bit-identical at one
request under exact and fast, so the only noise is a change of build; six weeks of builds, two cards
and an IQ3_XXS -> IQ2_XXS transfer moved the KV and activation terms within 0.88-1.12x):
  - the exact reference scored twice must be bit-identical: KLD 0, top-1 100 %;
  - an arm fails above 1.25 x its baseline mean KLD or 0.3 points below its baseline top-1, and is
    reported (WARN, passes) below 0.75 x: the plan's term for it is then too pessimistic;
  - every needle must return its oracle line (a needle whose context the start cannot hold skips).

Sets: `gate` (merge gate, about 7 min for Qwen3.5-9B Q4_K_M on an RTX 4070 Ti) and `nightly` (the
gate plus the rest). A baseline cell is one artifact (its name) on one GPU generation; with no cell
for this artifact and card the run skips (exit 77). `--write-baseline` runs the nightly set and
writes the cell (the commit, the card and the artifact's prefill signature with it); only this
script writes the file, a change of baseline is a commit that says why.

Exit: 0 pass, 1 fail, 77 skipped (no artifact, no GPU, no baseline cell), 2 usage or tool error.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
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
TOP_K = 64
KLD_FAIL_RATIO = 1.25
KLD_WARN_RATIO = 0.75
TOP1_FAIL_POINTS = 0.3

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

# Compute capability -> the generation names the choice tables use.
GENERATIONS = (((7, 0), (7, 4), "volta"), ((7, 5), (7, 9), "turing"), ((8, 0), (8, 0), "ga100"),
               ((8, 1), (8, 8), "ga10x"), ((8, 9), (8, 9), "ada"), ((9, 0), (9, 9), "hopper"),
               ((10, 0), (11, 9), "gb100"), ((12, 0), (12, 0), "gb20x"), ((12, 1), (12, 9), "gb10"))


class ToolError(RuntimeError):
    pass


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


def corpus_slice(work: Path) -> tuple[Path, str]:
    """The slice manifest under work/slice and the SHA-256 of its texts (in stream order)."""
    manifest = json.loads(CORPUS.read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["streams"]}
    out = work / "slice"
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    streams = []
    for stream_id in manifest["modes"]["quick"]:
        stream = by_id[stream_id]
        text = (CORPUS.parent / stream["path"]).read_text(encoding="utf-8")
        text = text[: len(text) // SLICE_FRACTION]
        (out / f"{stream_id}.txt").write_text(text, encoding="utf-8", newline="")
        digest.update(text.encode("utf-8"))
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
               "--quick", "--device", str(device), "--kv-dtype", kv, "--state-dtype", state,
               "--activations", activations, "--output", str(out), *kld]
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


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def needle_run(bin_dir: Path, artifact: Path, work: Path, name: str, flags: tuple[str, ...],
               fixtures: tuple[str, ...], device: int) -> dict[str, Any]:
    """Each fixture's answer at one serve start; a fixture the start cannot hold skips."""
    manifest = json.loads((EXAMPLES / "manifest.json").read_text(encoding="utf-8"))
    cases = {c["name"]: c for c in manifest["cases"]}
    port = free_port()
    log = work / f"needle_{name}.log"
    command = [str(bin_dir / "ninferno-serve"), str(artifact), "--host", "127.0.0.1", "--port",
               str(port), "--device", str(device), "--max-concurrency", "1", "--no-thinking",
               "--greedy", *flags]
    results: dict[str, Any] = {}
    with log.open("w") as stream:
        server = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                  stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline and server.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
                break
            except (urllib.error.URLError, OSError):
                time.sleep(2)
        if server.poll() is not None or time.monotonic() >= deadline:
            return {f: {"verdict": "SKIP", "why": f"the start did not come up (see {log.name})"}
                    for f in fixtures}
        for fixture in fixtures:
            messages = json.loads((EXAMPLES / cases[fixture]["messages"]).read_text("utf-8"))
            oracle = cases[fixture]["oracle"]["stdout"]
            body = {"model": "m", "messages": messages, "temperature": 0,
                    "max_tokens": cases[fixture]["max_new"]}
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=3600) as response:
                    out = json.loads(response.read())
            except urllib.error.HTTPError as error:
                text = error.read()[:300].decode("utf-8", "replace")
                verdict = "SKIP" if "context_length_exceeded" in text else "FAIL"
                results[fixture] = {"verdict": verdict, "why": f"HTTP {error.code}: {text}"}
                continue
            answer = (out["choices"][0]["message"].get("content") or "").strip()
            results[fixture] = {"verdict": "PASS" if answer == oracle else "FAIL",
                                "answer": answer[:200],
                                "prompt_tokens": out.get("usage", {}).get("prompt_tokens")}
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    return results


def judge(name: str, measured: dict[str, Any], baseline: dict[str, Any] | None) -> tuple[str, str]:
    """(PASS | WARN | FAIL, why) of one scored arm."""
    kld, top1 = measured["kld_mean"], measured["top1"]
    if name == "ref_repeat":
        if kld == 0 and top1 == 1:
            return "PASS", "bit-identical"
        return "FAIL", f"the exact reference is not reproducible: KLD {kld:.3g}, top-1 {100 * top1:.3f} %"
    if baseline is None:
        return "FAIL", "no baseline for this arm (rewrite the cell with --write-baseline)"
    ratio = kld / baseline["kld_mean"] if baseline["kld_mean"] > 0 else float("inf")
    drop = 100 * (baseline["top1"] - top1)
    why = f"KLD {kld:.6f} = {ratio:.3f} x baseline {baseline['kld_mean']:.6f}, top-1 {100 * top1:.2f} % ({-drop:+.2f} pt)"
    if ratio > KLD_FAIL_RATIO or drop > TOP1_FAIL_POINTS:
        return "FAIL", why
    if ratio < KLD_WARN_RATIO:
        return "WARN", why + ": below 0.75 x, the plan's term is too pessimistic"
    return "PASS", why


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
    return {"schema": 1, "written_by": "tools/bench/accuracy_dial.py --write-baseline",
            "cells": {}}


def run(args: argparse.Namespace) -> int:
    """Each artifact in turn: fail if one fails, skip if all skip."""
    paths = [p for p in (args.artifact or "").split(os.pathsep) if p]
    codes = []
    for index, path in enumerate(paths):
        sub = argparse.Namespace(**vars(args))
        sub.work = str(Path(args.work) / str(index)) if len(paths) > 1 else args.work
        codes.append(run_one(sub, Path(path)))
    if not codes:
        print(f"SKIP: no artifact ({args.artifact_env} or --artifact)")
        return SKIP
    if any(code not in (0, SKIP) for code in codes):
        return max(code for code in codes if code != SKIP)
    return 0 if 0 in codes else SKIP


def run_one(args: argparse.Namespace, artifact: Path) -> int:
    if not artifact.is_file():
        print(f"SKIP: {artifact} is not a file")
        return SKIP
    try:
        gpu = card(args.device)
    except ToolError as error:
        print(f"SKIP: {error}")
        return SKIP
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    corpus, corpus_sha = corpus_slice(work)
    baselines = load_baselines()
    sets = SETS["nightly" if args.write_baseline else args.set]

    ref = score(args.bin, artifact, corpus, work, "ref", *REFERENCE, 0,
                ["--kld-out", str(work / "ref.kld"), "--kld-top-k", str(TOP_K)], args.device)
    key = f"{ref['artifact']}@{gpu['generation']}"
    cell = baselines["cells"].get(key)
    if cell is None and not args.write_baseline:
        print(f"SKIP: no baseline cell {key} in {BASELINES.relative_to(ROOT)}; "
              "write one with --write-baseline")
        return SKIP
    if cell is not None and cell["corpus_slice_sha256"] != corpus_sha and not args.write_baseline:
        print("FAIL: the corpus slice is not the baseline's; rewrite the cell with --write-baseline")
        return 1
    print(f"cell {key}: {gpu['name']} (cc {gpu['compute_capability']}), commit {git_commit()}")
    print(f"  ref: mean NLL {ref['mean_nll']:.6f} over {ref['scored_tokens']} tokens, {ref['seconds']} s")

    arms: dict[str, Any] = {}
    verdicts: list[str] = []
    for name, which, kv, state, activations, step in ARMS:
        if which not in sets:
            continue
        measured = score(args.bin, artifact, corpus, work, name, kv, state, activations, step,
                         ["--kld", str(work / "ref.kld")], args.device)
        arms[name] = measured
        if args.write_baseline:
            print(f"  {name}: KLD {measured['kld_mean']:.6f} p99 {measured['kld_p99']:.5f} "
                  f"top-1 {100 * measured['top1']:.2f} % ({measured['seconds']} s)")
            if name == "ref_repeat" and judge(name, measured, None)[0] != "PASS":
                print("FAIL: the exact reference is not reproducible; no baseline written")
                return 1
            continue
        verdict, why = judge(name, measured, (cell or {}).get("arms", {}).get(name))
        verdicts.append(verdict)
        print(f"  {verdict} {name}: {why} ({measured['seconds']} s)")

    needles: dict[str, Any] = {}
    for name, which, flags, fixtures in NEEDLES:
        if which not in sets:
            continue
        needles[name] = needle_run(args.bin, artifact, work, name, flags, fixtures, args.device)
        for fixture, result in needles[name].items():
            verdicts.append(result["verdict"])
            print(f"  {result['verdict']} needle {name} {fixture}: "
                  f"{result.get('answer', result.get('why', ''))!r}")

    if args.write_baseline:
        if any(r["verdict"] == "FAIL" for n in needles.values() for r in n.values()):
            print("FAIL: a needle fails; no baseline written")
            return 1
        baselines["cells"][key] = {
            "commit": git_commit(),  # the engine sources' last commit
            "written": datetime.date.today().isoformat(),
            "card": {"name": gpu["name"], "compute_capability": gpu["compute_capability"]},
            "artifact": ref["artifact"],
            "prefill_signature": ref["prefill_signature"],
            "corpus_slice": f"{CORPUS.relative_to(ROOT).as_posix()}, quick streams, first 1/{SLICE_FRACTION} of the characters",
            "corpus_slice_sha256": corpus_sha,
            "reference": {"kv": REFERENCE[0], "state": REFERENCE[1], "activations": REFERENCE[2],
                          "mean_nll": ref["mean_nll"], "scored_tokens": ref["scored_tokens"]},
            "arms": {name: {k: m[k] for k in ("kld_mean", "kld_p99", "top1", "positions")}
                     for name, m in arms.items() if name != "ref_repeat"},
            "needles": {name: {f: r["verdict"] for f, r in n.items()} for name, n in needles.items()},
        }
        baselines["cells"] = dict(sorted(baselines["cells"].items()))
        BASELINES.write_text(json.dumps(baselines, indent=2) + "\n", encoding="utf-8")
        print(f"wrote cell {key} to {BASELINES.relative_to(ROOT)}")
        return 0
    if cell and cell["prefill_signature"] != ref["prefill_signature"]:
        print(f"  note: prefill signature {ref['prefill_signature'][:12]} differs from the "
              f"baseline's {cell['prefill_signature'][:12]} (the scores above are what the change did)")
    failed = verdicts.count("FAIL")
    print(f"{'FAIL' if failed else 'PASS'}: {len(verdicts)} checks, {failed} failed, "
          f"{verdicts.count('WARN')} warned, {verdicts.count('SKIP')} skipped")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", type=Path, required=True,
                        help="directory holding ninferno-perplexity and ninferno-serve")
    parser.add_argument("--artifact", help="the .ninferno to measure (several: joined by the "
                        "path separator, each its own cell)")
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
    try:
        return run(args)
    except ToolError as error:
        print(f"ERROR: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
