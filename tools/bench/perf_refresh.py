#!/usr/bin/env python3
"""perf_refresh.py: the plan that measures again, on a new build, every speed setting bench.jsonl holds
for one GPU, the same way (docs/performance/methodology.md), so the published numbers belong to that
build.

    perf_refresh.py plan --gpu "RTX 5090" [--jsonl docs/performance/data/bench.jsonl]
                         [--serve ninferno-serve] [--port 8080] [--out new.jsonl] [--version 0.1.0-beta.1]
        prints a bash script: for each server setting (recipe and server flags), start ninferno-serve,
        wait until it answers, run tools/bench/perf_matrix.py with the setting's labels at its
        concurrencies, stop the server. Settings the README table shows (a GPU x model pair's
        fastest one stream and fastest all-streams row) come first, so a night that ends early
        still refreshes what readers see first.
    perf_refresh.py merge --new new.jsonl [--jsonl docs/performance/data/bench.jsonl]
        replaces, in bench.jsonl, every speed row the new file measures again (same GPU, model,
        recipe, speculation, drafts, KV, activations, flags, concurrency, prompt set and metric) by
        the new row, slower or faster, and appends the rest. Quality rows (perplexity, kld) stay.

A row's flags are the server flags it was measured with; speculation is named explicitly
(--spec, --draft-tokens) where the row's flags left it to the server's default, so a changed default
does not change the setting (the server then reports the drafter as explicit, and
tools/spec_gate.py leaves the row out). With plan --default-spec such a row is measured with the
default instead: the automatic decision, as the gate pairs it with its --spec none twin. It is
planned under the old row's spec and draft_tokens labels (its key), and merge then labels it with
what its server ran (served_speculation.config), so the pages name and reproduce that setting. Only NInferno's own rows (engine "ninferno") are planned.
"""
import argparse
import json
import re
import shlex
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEED = ("prefill", "decode", "decode_aggregate")


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def key(r):
    """The setting a speed row measures; a new row with the same key replaces it."""
    return (r.get("machine", {}).get("gpu_name"), r.get("model"), r.get("recipe"), r.get("spec", "none"),
            r.get("draft_tokens"), r.get("kv", "auto"), r.get("activations") or "fast", (r.get("flags") or "").strip(),
            r.get("concurrency"), r.get("prompt_set"), r.get("metric"))


def left_to_default(r):
    """A row whose flags name no --spec and whose server chose the speculation it ran."""
    served = r.get("served_speculation") or {}
    return ("--spec" not in shlex.split(r.get("flags") or "") and bool(served.get("config"))
            and served.get("selection") != "explicit")


def setting(r):
    """key() without the speculation labels (spec, draft_tokens)."""
    k = key(r)
    return k[:3] + k[5:]


def server_flags(r, default_spec=False):
    flags = shlex.split(r.get("flags") or "")
    spec = r.get("spec") or "none"
    if "--spec" not in flags and spec != "none" and not default_spec:
        flags += ["--spec", spec]
        if r.get("draft_tokens"):
            flags += ["--draft-tokens", str(r["draft_tokens"])]
    if "--kv-dtype" not in flags and (r.get("kv") or "auto") != "auto":
        flags += ["--kv-dtype", r["kv"]]
    if "--activations" not in flags and (r.get("activations") or "fast") != "fast":
        flags += ["--activations", r["activations"]]
    return flags


def readme_first(rows):
    """The (recipe, flags) of each model's fastest one-stream and fastest all-streams chat row."""
    best = {}
    for r in rows:
        if r.get("metric") != "decode_aggregate":
            continue
        c = r.get("concurrency") or 1
        slot = (r.get("model"), "one" if c == 1 else "all")
        if slot not in best or r["value"] > best[slot]["value"]:
            best[slot] = r
    return {(r.get("recipe"), (r.get("flags") or "").strip()) for r in best.values()}


def gpu_name(rows, part):
    """The one GPU name `part` selects: a name equal to it, else the only name containing it. "RTX 4070 Ti"
    is in both "NVIDIA GeForce RTX 4070 Ti" and "... RTX 4070 Ti SUPER": that is ambiguous, not both."""
    names = sorted({n for r in rows if part in (n := r.get("machine", {}).get("gpu_name") or "")})
    if part in names:
        return part
    if len(names) > 1:
        sys.exit(f"perf_refresh.py: {part!r} names several GPUs; pass one of: " + "; ".join(names))
    return names[0] if names else None


def plan(args):
    rows = [r for r in load(args.jsonl)
            if r.get("metric") in SPEED and (r.get("engine") or "ninferno") == "ninferno"]
    name = gpu_name(rows, args.gpu)
    rows = [r for r in rows if name and r.get("machine", {}).get("gpu_name") == name]
    if not rows:
        sys.exit(f"perf_refresh.py: no speed rows for a GPU named like {args.gpu!r}")
    groups = OrderedDict()
    for r in rows:
        groups.setdefault((r.get("recipe"), (r.get("flags") or "").strip()), []).append(r)
    first = readme_first(rows)
    order = sorted(groups, key=lambda g: (g not in first, g[0] or "", g[1]))
    out = [
        "#!/usr/bin/env bash",
        f"# perf_refresh.py plan for {args.gpu}: {len(order)} server settings, {len(rows)} rows; "
        f"rows appended to {args.out}",
        "set -u",
        f"SERVE=${{SERVE:-{args.serve}}}",
        f"PORT=${{PORT:-{args.port}}}",
        f"OUT=${{OUT:-{args.out}}}",
        "ROOT=${ROOT:-.}  # a checkout of the repository: perf_matrix.py and its prompts",
        "wait_ready() { for _ in $(seq 1 900); do curl -sf \"http://127.0.0.1:$PORT/v1/models\" >/dev/null && return 0; "
        "kill -0 \"$1\" 2>/dev/null || return 1; sleep 2; done; return 1; }",
        "",
    ]
    for i, g in enumerate(order, 1):
        rs = groups[g]
        r0 = rs[0]
        flags = server_flags(r0, args.default_spec)
        conc = sorted({r.get("concurrency") or 1 for r in rs if r["metric"] == "decode_aggregate"})
        long_ = any(r["metric"] in ("prefill", "decode") for r in rs)
        long_answers = any((r.get("prompt_set") or "").endswith("_long") for r in rs)
        source = shlex.split(r0["recipe"] or r0["model"])
        bench = [args.python or "python3", "$ROOT/tools/bench/perf_matrix.py", "--port", "$PORT",
                 "--jsonl", "$OUT", "--model", r0["model"], "--recipe", r0["recipe"] or r0["model"],
                 "--spec", r0.get("spec") or "none", "--kv", r0.get("kv") or "auto",
                 "--activations", r0.get("activations") or "fast", "--flags", r0.get("flags") or "",
                 "--server-log", f"refresh_{i}.log",
                 "--concurrency", ",".join(map(str, conc or [1]))]
        if r0.get("draft_tokens"):  # a label of the row (its key), not a server flag
            bench += ["--draft-tokens", str(r0["draft_tokens"])]
        if args.version:
            bench += ["--version", args.version]
        if not long_:
            bench.append("--skip-long")
        if not conc:
            bench.append("--skip-chat")
        if long_answers:
            bench.append("--long-answers")
        q = lambda xs: " ".join(x if x.startswith("$") else shlex.quote(x) for x in xs)
        mark = " (README)" if g in first else ""
        out += [f"echo \"== {i}/{len(order)}{mark}: {r0['model']} {' '.join(flags)}\"",
                f"\"$SERVE\" {q(source)} {q(flags)} --host 127.0.0.1 --port \"$PORT\" > \"refresh_{i}.log\" 2>&1 &",
                "PID=$!",
                f"if wait_ready $PID; then {q(bench)} || echo \"perf_matrix failed: {i}\"; "
                f"else echo \"server did not start: {i} (refresh_{i}.log)\"; fi",
                "kill $PID 2>/dev/null; wait $PID 2>/dev/null", ""]
    out.append("echo REFRESHDONE")
    print("\n".join(out))


def served_labels(r):
    """A row that left speculation to the default (plan --default-spec) carries, once merged, the
    labels of what its server ran (served_speculation.config: "dflash:7", "mtp:3" or "plain"), so the
    pages name that setting and reproduce it; it replaced the old row by the labels it was planned
    with."""
    served = r.get("served_speculation") or {}
    config = served.get("config")
    if "--spec" in shlex.split(r.get("flags") or "") or served.get("selection") == "explicit" or not config:
        return r
    out = dict(r)
    if config == "plain":
        out["spec"], out["draft_tokens"] = "none", None
    else:
        # "mtp:3+head" (the MTP head with its proposal head) drafts 3 deep: the leading digits
        spec, _, depth = config.partition(":")
        digits = re.match(r"\d+", depth)
        out["spec"], out["draft_tokens"] = spec, int(digits.group()) if digits else r.get("draft_tokens")
    return out


def newest_default(rows):
    """Rows as given, but of the rows left to the default only the last one of each setting()."""
    last = {setting(r): i for i, r in enumerate(rows) if left_to_default(r)}
    return [r for i, r in enumerate(rows) if not left_to_default(r) or last[setting(r)] == i]


def merge(args):
    old = load(args.jsonl)
    # one setting left to the default once, even when a file holds two runs of it
    new = newest_default([r for r in load(args.new) if r.get("metric") in SPEED])
    fresh = {key(r): r for r in new}
    # a row left to the default is one setting whatever its server ran: a re-measure planned from the
    # unmerged file (planned labels) replaces the row an earlier merge relabelled (#1465)
    fresh_default = {setting(r) for r in new if left_to_default(r)}
    kept, dropped = [], 0
    for r in old:
        if r.get("metric") in SPEED and (key(r) in fresh or (left_to_default(r) and setting(r) in fresh_default)):
            dropped += 1
            continue
        kept.append(r)
    added = [served_labels(r) for r in fresh.values()]
    Path(args.jsonl).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept + added),
                                encoding="utf-8", newline="\n")
    print(f"perf_refresh.py: {dropped} old rows dropped, {len(added)} rows added, {len(kept) + len(added)} rows")


def dedup(args):
    """Drop rows left to the default that a later row of the same setting() superseded (#1465)."""
    rows = load(args.jsonl)
    speed = [r for r in rows if r.get("metric") in SPEED]
    by_date = sorted(range(len(speed)), key=lambda i: (str(speed[i].get("date") or ""), i))
    newest = {}
    for i in by_date:
        if left_to_default(speed[i]):
            newest[setting(speed[i])] = i
    keep = {id(speed[i]) for i in range(len(speed))
            if not left_to_default(speed[i]) or newest[setting(speed[i])] == i}
    out = [r for r in rows if r.get("metric") not in SPEED or id(r) in keep]
    Path(args.jsonl).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                                encoding="utf-8", newline="\n")
    print(f"perf_refresh.py: {len(rows) - len(out)} superseded rows dropped, {len(out)} rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--gpu", required=True, help="nvidia-smi's GPU name or a part of it that names one GPU, e.g. 'RTX 5090'")
    p.add_argument("--jsonl", default=str(ROOT / "docs/performance/data/bench.jsonl"))
    p.add_argument("--serve", default="ninferno-serve")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--out", default="refresh.jsonl")
    p.add_argument("--version")
    p.add_argument("--python", help="the interpreter for perf_matrix.py (default: python3)")
    p.add_argument("--default-spec", action="store_true",
                   help="measure a row whose flags leave speculation to the server's default with "
                        "that default (the automatic decision tools/spec_gate.py judges), not with "
                        "its recorded drafter named"),
    m = sub.add_parser("merge")
    m.add_argument("--new", required=True)
    m.add_argument("--jsonl", default=str(ROOT / "docs/performance/data/bench.jsonl"))
    d = sub.add_parser("dedup", help="drop rows left to the default that a newer row of the same setting superseded")
    d.add_argument("--jsonl", default=str(ROOT / "docs/performance/data/bench.jsonl"))
    args = ap.parse_args()
    {"plan": plan, "merge": merge, "dedup": dedup}[args.cmd](args)


if __name__ == "__main__":
    main()
