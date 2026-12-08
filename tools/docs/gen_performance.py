#!/usr/bin/env python3
"""Generate NInferno's performance pages from measured data.

Three levels, each one deeper than the last:
  README.md                                the summary line against other engines and the GPU x model table
                                           (single stream / all streams), between the perf markers;
                                           the Qwen4 section's speed table (QWEN4_ROWS), between
                                           the perf-qwen4 markers
  docs/performance/README.md               the same table for every model measured
  docs/performance/gpus/<gpu>.md           level 2: every model on one GPU, its best setting
  docs/performance/models/<model>.md       level 2: one model on every GPU, its best setting
  docs/performance/runs/<gpu>/<model>.md   level 3: every setting measured for the pair, the commands
                                           that reproduce them, and the quality measurements
  docs/performance/launch.md               the fastest measured command per model, GPU and workload
  docs/performance/compare/**              NInferno against other engines on identical inputs
                                           (tools/docs/perf_compare.py): a summary, one page per GPU,
                                           model and engine

Inputs (docs/performance/data/):
  bench.jsonl   one measurement per line: machine {gpu_name, sm, vram_gb, power_limit_w, driver,
                cuda}, model (Hugging Face id or name), recipe ("org/repo --quant LABEL"), spec,
                draft_tokens, kv, kv_chosen (the format kv auto took, when recorded),
                activations (--activations, default "fast"), metric, prompt_len, prompt_set, concurrency, context, repeats,
                value, spread, unit, date, version, flags, engine (default "ninferno"), out_tokens
                (completion tokens per request, default 512), commit
                (the NInferno git commit of the build, when known; tools/spec_gate.py reads it)
                metric: prefill | decode (one stream after a long prompt) | decode_aggregate
                (short chats, all streams together) | perplexity | acceptance | greedy_match
  gpus.json     {"<slug>": {"name", "chip", "sm", "vram_gb", "match": [nvidia-smi names]}}
  models.json   {"<slug>": {"name", "hf", "family", "params", "label": [line, line],
                "readme": true when the project README's table shows it, "native": the format its own
                checkpoint ships in, e.g. "MXFP4", "about": paragraphs its model page opens with}}, in
                table order. A recipe "org/name --recipe NAME" (NInferno's own conversion of a
                checkpoint) is labelled by its recipe, as "org/name --quant LABEL" by its label.
  compare.jsonl the strict engine comparisons' rows, NInferno's and other engines' (perf_compare.py)

bench.jsonl holds NInferno's speed rows and the quality rows; other engines' speed rows belong in
compare.jsonl, where they are compared only on identical inputs.

--check exits 1 (printing a diff) when a page on disk differs from what the data generates.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_compare  # noqa: E402  (the strict comparisons' pages)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "performance" / "data"
OUT = ROOT / "docs" / "performance"
README = ROOT / "README.md"
MARKERS = {"perf": ("<!-- perf:begin -->", "<!-- perf:end -->"),
           "summary": ("<!-- perf-summary:begin -->", "<!-- perf-summary:end -->"),
           "qwen4": ("<!-- perf-qwen4:begin -->", "<!-- perf-qwen4:end -->")}
# The README's Qwen4 table: (GPU, quantization) in its order, each at the setting `auto` runs on
# the 2026-12-07 files (mtp x3) with plain decoding beside it, one short chat to eight at once.
QWEN4_MODEL = "qwen4-35b-a3b"
QWEN4_ROWS = (("rtx5090", "UD-Q4_K_M"), ("rtx5090", "UD-IQ3_XXS"), ("rtx4090", "UD-IQ3_XXS"),
              ("rtx3090", "UD-IQ3_XXS"), ("rtx3090", "UD-Q4_K_M"), ("rtx5070ti", "UD-IQ2_XXS"),
              ("rtx4070tisuper", "UD-IQ2_XXS"))
QWEN4_SPEC = "mtp ×3"
REQUIRED = ("machine", "model", "recipe", "metric", "value", "date")
SPEED = ("prefill", "decode", "decode_aggregate")
QUALITY = ("perplexity", "kld", "acceptance", "greedy_match")
OURS = "ninferno"


# --- loading ------------------------------------------------------------------------------------

NATIVE = {}  # lower-case HF id -> the format its own checkpoint ships in (models.json "native")


def load():
    gpus = json.loads((DATA / "gpus.json").read_text(encoding="utf-8"))
    models = json.loads((DATA / "models.json").read_text(encoding="utf-8"))
    NATIVE.update({info["hf"].lower(): info["native"] for info in models.values() if info.get("native")})
    by_name = {n: g for g, info in gpus.items() for n in info["match"]}
    by_hf = {info["hf"].lower(): m for m, info in models.items()}
    by_hf.update({info["hf"].split("/")[-1].lower(): m for m, info in models.items()})
    rows, problems = [], []
    for n, line in enumerate((DATA / "bench.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        missing = [k for k in REQUIRED if k not in r]
        gpu = by_name.get(r.get("machine", {}).get("gpu_name"))
        if missing:
            problems.append(f"bench.jsonl:{n}: missing {missing}")
        elif gpu is None:
            problems.append(f"bench.jsonl:{n}: no gpus.json entry matches {r['machine'].get('gpu_name')!r}")
        elif r["metric"] == "decode_per_request":
            continue  # the per-request view of a chat wave; the pages show the aggregate
        elif r["model"].lower() not in by_hf:
            problems.append(f"bench.jsonl:{n}: no models.json entry for {r['model']!r}")
        elif r["metric"] not in SPEED + QUALITY:
            problems.append(f"bench.jsonl:{n}: unknown metric {r['metric']!r}")
        elif r["metric"] == "prefill" and not r.get("prompt_len"):
            problems.append(f"bench.jsonl:{n}: prefill without prompt_len")
        elif r["metric"] in SPEED and r.get("engine", OURS) != OURS:
            problems.append(f"bench.jsonl:{n}: a {r['engine']} speed row: other engines' rows go to compare.jsonl")
        else:
            r["_gpu"], r["_model"] = gpu, by_hf[r["model"].lower()]
            r.setdefault("engine", OURS)
            r.setdefault("spec", "none")
            r.setdefault("kv", "auto")
            r.setdefault("activations", "fast")
            r.setdefault("concurrency", 1)
            rows.append(r)
    return gpus, models, rows, problems


# --- formatting ---------------------------------------------------------------------------------

HUB_REPO = re.compile(r"^([A-Za-z0-9][\w.-]*/[\w.-]+)(\s+.*)?$")


def weights(recipe, link=True):
    """A recipe that starts with a Hugging Face repository links it: "org/name --quant LABEL"."""
    m = HUB_REPO.match(recipe)
    if not m:
        return recipe
    label = re.sub(r"--(quant|recipe)[\s=]+", "", m.group(2) or "").strip()
    repo = f"[`{m.group(1)}`](https://huggingface.co/{m.group(1)})" if link else f"`{m.group(1)}`"
    return f"{repo} {label}".rstrip()


def weights_short(recipe):
    """A narrow column's weights: the quantization, linked to its repository, the repository in the
    title: [UD-Q4_K_XL](https://huggingface.co/unsloth/... "unsloth/Qwen3.8-27B-GGUF")."""
    m = HUB_REPO.match(recipe)
    if not m:
        return f"`{quant(recipe)}`"
    # No --quant: the publisher's own checkpoint, named by its format where models.json gives one
    # ("native": "MXFP4" for gpt-oss). Inline code: a quant name copies whole and does not wrap.
    label = quant(recipe) if re.search(r"--(quant|recipe)[\s=]+\S", recipe) else NATIVE.get(m.group(1).lower(), "original")
    return f"[`{label}`](https://huggingface.co/{m.group(1)}{hint(m.group(1))})"


def repos(recipes):
    """The Hugging Face repositories of these recipes, linked, in first-seen order."""
    seen = []
    for r in recipes:
        m = HUB_REPO.match(r)
        if m and m.group(1) not in seen:
            seen.append(m.group(1))
    return ", ".join(f"[`{s}`](https://huggingface.co/{s})" for s in seen)


def gpu_short(g, info, base, full=False):
    """A GPU on one line, spaces unbreakable: the full name (full, where the table has room) or the
    label's first line (the README matrix); the name, memory and chip in the title."""
    shown = info["name"] if full or not info.get("label") else info["label"][0]
    name = info["name"] if info["name"].endswith(" GB") else f"{info['name']} {info['vram_gb']} GB"
    return (f"[{shown.replace(' ', '&nbsp;')}]({base}gpus/{g}.md"
            f"{hint(name + ' (' + info['chip'] + ', sm_' + str(info['sm']) + ')')})")


def quant(recipe):
    """The quantization alone, for the narrow columns: "UD-Q4_K_XL", or the repository name."""
    m = re.search(r"--(?:quant|recipe)[\s=]+(\S+)", recipe)
    return m.group(1) if m else recipe.split()[0].split("/")[-1]


def fmt(v):
    if v is None:
        return "–"
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def spec_label(r):
    if r.get("spec") in ("none", "", None):
        return "off"
    return f"{r['spec']} ×{r['draft_tokens']}" if r.get("draft_tokens") else r["spec"]


def prompt_k(r):
    m = re.match(r"long(\d+)k", r.get("prompt_set") or "")
    if m:
        return int(m.group(1))
    return round(r["prompt_len"] / 1000) if r.get("prompt_len") else 0


def day(r):
    return r["date"][:10]


REGISTRY = ROOT / "src" / "spec" / "data" / "drafter_registry.json"
_BUILTIN_MTP = None  # lower-case repository ids of the models whose MTP layers are in their own weights


def builtin_mtp(model):
    """Whether `model`'s "mtp" speculation runs MTP layers inside its own weights (Qwen3.5 to Qwen4), as
    the drafter registry declares them (kind "mtp"), rather than a separate download labelled mtp (the
    Gemma 4 assistant, Nemotron's MTP sidecar)."""
    global _BUILTIN_MTP
    if _BUILTIN_MTP is None:
        _BUILTIN_MTP = set()
        for entry in json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]:
            if any(d.get("kind") == "mtp" for d in entry.get("drafters", [])):
                match = entry.get("match", {})
                _BUILTIN_MTP.update(s.lower() for s in match.get("repos", []) + match.get("lineage", []))
    return model.lower() in _BUILTIN_MTP


def command(r, concurrency, context=False):
    """The server command line that reproduces a setting (the defaults choose everything else). A row
    measured under --spec auto (its flags name no --spec) reproduces with auto, not the depth auto took;
    `context`: the measured --max-context too (a long prompt needs the context it was measured with).
    --with-drafters only where the setting drafts with a separate download (DFlash, DFlash2, the Gemma 4
    assistant, Nemotron's MTP file): MTP layers in the model's own weights need none."""
    parts = ["ninferno-serve", r["recipe"]]
    flags = r.get("flags") or ""
    if r.get("spec") not in ("none", "", None) and not (r["spec"] == "mtp" and builtin_mtp(r["model"])):
        parts.append("--with-drafters")
    if r.get("spec") in ("none", "", None) and re.search(r"--spec\s", flags):
        parts.append("--spec none")  # measured with --spec none; an auto row that served plain stays auto
    elif r["spec"] != "auto" and r.get("draft_tokens") and re.search(r"--spec\s", flags):
        parts.append(f"--spec {r['spec']} --draft-tokens {r['draft_tokens']}")
        if "--lm-head-draft" in flags:
            parts.append("--lm-head-draft")
    if context and (m := re.search(r"--max-context[\s=]+(\d+)", flags)):
        parts.append(f"--max-context {m.group(1)}")
    if r.get("kv") not in ("auto", None):
        parts.append(f"--kv-dtype {r['kv']}")
    if r.get("activations", "fast") != "fast":
        parts.append(f"--activations {r['activations']}")
    if concurrency > 1:
        parts.append(f"--max-concurrency {concurrency}")
    return " ".join(parts)


def kv_label(kv, recs):
    """The KV column: the asked format, and for "auto" the format(s) the server's choice took where the rows
    recorded it (kv_chosen, perf_matrix.py --server-log), as "auto (bf16)"."""
    chosen = sorted({r["kv_chosen"] for r in recs if r.get("kv_chosen")})
    return f"{kv} ({'/'.join(chosen)})" if kv == "auto" and chosen else kv


# --- collecting ---------------------------------------------------------------------------------

def setting(r):
    return (r["recipe"], spec_label(r), r["kv"], r["activations"])


def collect(rows):
    """({(gpu, model): {setting: {cell: record}}} of our speed rows, {(gpu, model): [quality rows]})."""
    speed = defaultdict(lambda: defaultdict(dict))
    quality = defaultdict(list)
    for r in rows:
        key = (r["_gpu"], r["_model"])
        if r["metric"] in QUALITY:
            quality[key].append(r)
        else:
            cell = ("prefill", prompt_k(r)) if r["metric"] == "prefill" else \
                ("long", prompt_k(r)) if r["metric"] == "decode" else ("chat", r["concurrency"])
            old = speed[key][setting(r)].get(cell)
            if old is None or old["date"] <= r["date"]:  # the latest measurement of a cell wins
                speed[key][setting(r)][cell] = r
    return speed, quality


def best_single(settings):
    """(record, setting) of the fastest single stream: one short chat at a time."""
    cands = [(c[("chat", 1)], s) for s, c in settings.items() if ("chat", 1) in c]
    return max(cands, key=lambda x: x[0]["value"]) if cands else (None, None)


def best_multi(settings):
    """(record, setting) of the most tokens per second over all streams, at any concurrency > 1."""
    cands = [(r, s) for s, c in settings.items() for k, r in c.items() if k[0] == "chat" and k[1] > 1]
    return max(cands, key=lambda x: x[0]["value"]) if cands else (None, None)


def best_long(settings):
    """The fastest prefill and the fastest decode after a long prompt of the same length, each at
    its own best setting (speculation does not change the prefill; the two need not agree)."""
    cands = [c[k] for c in settings.values() for k in c if k[0] == "long"]
    if not cands:
        return None, None
    r = max(cands, key=lambda x: x["value"])
    pres = [c[k] for c in settings.values() for k in c if k == ("prefill", prompt_k(r))]
    return (max(pres, key=lambda x: x["value"]) if pres else None), r


# --- level 1: README and the matrix ---------------------------------------------------------------

def sort_present(order, present):
    return [k for k in order if k in present]




def hint(text):
    """A link title: GitHub shows it when the pointer rests on the link. Double quotes would end it."""
    return ' "' + text.replace('"', "'") + '"'


def cell(settings, url, notes=None):
    """A matrix cell: "one stream / all streams", each number its own link to the run with its own
    title (what it was measured with), the slash plain text and the concurrency of the latter a
    superscript: [58.9] / [140<sup>8</sup>]."""
    parts = []
    for name, (rec, s) in (("one stream", best_single(settings)), ("all streams", best_multi(settings))):
        if rec is None:
            parts.append("–")
            continue
        users = f" at {rec['concurrency']} streams" if name == "all streams" else ""
        spec = "no speculation" if s[1] == "off" else s[1]
        mode = "" if s[3] == "fast" else f", --activations {s[3]}"
        title = f"{name}: {fmt(rec['value'])} tok/s{users}, {quant(s[0])}, {spec}{mode}, measured {day(rec)}"
        number = fmt(rec["value"]) + (f"<sup>{rec['concurrency']}</sup>" if name == "all streams" else "")
        parts.append(f"[{number}]({url}{hint(title)})" + (notes.mark(rec.get("note")) if notes else ""))
    return " / ".join(parts)


def label(info):
    """A table heading on two lines where the data gives one ("label": ["Qwen3.6", "35B-A3B"]), so
    more columns fit a normal window."""
    return "<br>".join(info["label"]) if info.get("label") else info["name"]


def matrix(gpus, models, speed, base, readme_only=False):
    """GPU rows x model columns; readme_only: the models marked "readme" in models.json (the current
    ones the project README shows; the performance index shows every model measured)."""
    present_g = {k[0] for k in speed}
    cols = [m for m in sort_present(models, {k[1] for k in speed})
            if not readme_only or models[m].get("readme")]
    lines = ["| GPU | " + " | ".join(
        f"[{label(models[m])}]({base}models/{m}.md{hint(models[m]['family'] + ', ' + models[m]['params'])})"
        for m in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    notes = Notes()  # a measured row's own note (bench.jsonl "note"), as a footnote under the table
    for g in sort_present(gpus, present_g):
        if not any((g, m) in speed for m in cols):
            continue
        info = gpus[g]
        row = [gpu_short(g, info, base).replace("[", "[**", 1).replace("](", "**](", 1)]
        for m in cols:
            row.append(cell(speed[(g, m)], f"{base}runs/{g}/{m}.md", notes) if (g, m) in speed else "")
        lines.append("| " + " | ".join(row) + " |")
    return lines + notes.lines(), cols


def stamp(recs, base):
    dates = sorted({day(r) for r in recs})
    versions = sorted({r["version"] for r in recs if r.get("version")})
    when = dates[-1] if len(dates) == 1 else f"{dates[0]} – {dates[-1]}"
    ver = f" · NInferno {', '.join(versions)}" if versions else ""
    return f"<sub>Measured {when}{ver} · [methodology]({base}methodology.md)</sub>"


def qwen4_table(gpus, speed):
    """The README's Qwen4 speed table: per QWEN4_ROWS row, the QWEN4_SPEC setting's short-chat
    throughput at 1, 4 and 8 requests (a link to the run page), plain decoding in brackets; a
    cell with no QWEN4_SPEC row shows plain decoding alone, marked ³ (the README says why)."""
    lines = ["| GPU | Quant | 1 request | 4 requests | 8 requests |", "|---|---|---:|---:|---:|"]
    for g, q in QWEN4_ROWS:
        settings = speed.get((g, QWEN4_MODEL), {})

        def at(spec):
            for s, cells in settings.items():
                if s[1] == spec and quant(s[0]) == q and s[2] == "auto" and s[3] == "fast":
                    return cells
            return {}

        drafted, plain = at(QWEN4_SPEC), at("off")
        url = f"docs/performance/runs/{g}/{QWEN4_MODEL}.md"
        cells = []
        for c in (1, 4, 8):
            d, p = drafted.get(("chat", c)), plain.get(("chat", c))
            if d is not None:
                cells.append(f"[{fmt(d['value'])}]({url})" + (f" ({fmt(p['value'])})" if p else ""))
            elif p is not None:
                cells.append(f"{fmt(p['value'])}³")
            else:
                cells.append("–")
        info = gpus[g]
        memory = f" ({info['vram_gb']:.0f} GB)" if info.get("vram_gb", 0) <= 16 else ""
        lines.append(f"| {info['name'].replace('NVIDIA ', '').replace('GeForce ', '')}{memory} | `{q}` | "
                     + " | ".join(cells) + " |")
    return lines


def readme_blocks(gpus, models, speed, groups):
    table, _ = matrix(gpus, models, speed, "docs/performance/", readme_only=True)
    recs = [r for s in speed.values() for c in s.values() for r in c.values()]
    perf = ["Tokens per second, best settings: **one stream / all streams**, superscript = concurrent "
            "streams. Click a GPU, model or number for details "
            "([all GPUs and models](docs/performance/README.md)).", "",
            *table, "", stamp(recs, "docs/performance/")]
    return {"perf": perf, "summary": perf_compare.readme_line(groups, "docs/performance/"),
            "qwen4": qwen4_table(gpus, speed)}


def page_index(gpus, models, speed, groups):
    table, _ = matrix(gpus, models, speed, "")
    recs = [r for s in speed.values() for c in s.values() for r in c.values()]
    lines = ["# NInferno performance", "",
             "Tokens per second, models converted by `ninferno-serve` from Hugging Face as published. "
             "Cell: **one stream / all streams**, superscript = concurrent streams, each at its best "
             "setting. A GPU or model opens its page; a cell opens every setting measured, with "
             "commands ([methodology](methodology.md)). [How to launch each model](launch.md): the "
             "fastest measured command per GPU and workload.", "",
             *table, "", stamp(recs, "")]
    summary = perf_compare.summary_table(groups, "compare/")
    if summary:
        lines += ["", "## Against other engines", "",
                  "NInferno's tokens per second over other engines' on identical inputs: the same weights file, "
                  "speculation and depth, KV width, prefill batch and prompts ([every comparison and the "
                  "rules](compare/README.md)). Each cell: the median ratio, the lowest and highest, and how many "
                  "NInferno wins of all.", "", *summary]
    return "\n".join(lines + [""])


# --- level 2: one GPU, one model ------------------------------------------------------------------

LEVEL2_HEAD = ["Weights", "One stream", "All streams", "Prefill 24K", "Decode @24K"]


def level2_row(first, settings, link):
    s1, set1 = best_single(settings)
    sm, _ = best_multi(settings)
    pre, long = best_long(settings)
    w = weights_short(set1[0] if set1 else next(iter(settings))[0])
    multi = f"{fmt(sm['value'])}<sup>{sm['concurrency']}</sup>" if sm else "–"
    return "| " + " | ".join([first, w, fmt(s1["value"] if s1 else None), multi,
                              fmt(pre["value"] if pre else None), fmt(long["value"] if long else None),
                              f"[details]({link})"]) + " |"


def footer(recs):
    dates = sorted({day(r) for r in recs})
    versions = sorted({r["version"] for r in recs if r.get("version")})
    machines = sorted({(r["machine"]["gpu_name"], r["machine"].get("driver", "?"),
                        r["machine"].get("power_limit_w")) for r in recs}, key=str)
    parts = [f"Measured {dates[0]}" + (f" to {dates[-1]}" if len(dates) > 1 else "")]
    if versions:
        parts.append(f"NInferno {', '.join(versions)}")
    parts += [f"{n}, driver {d}" + (f", {w:g} W" if w else "") for n, d, w in machines]
    return f"<sub>{' · '.join(parts)} · [methodology](../methodology.md)</sub>"


def page_gpu(g, gpus, models, speed):
    info = gpus[g]
    lines = [f"# {info['name']}", "",
             f"{info['chip']}, sm_{info['sm']}, {info['vram_gb']} GB · [all GPUs and models](../README.md)", "",
             "Each model on this GPU, tokens per second, each column at its best setting: one stream, all "
             "streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.", "",
             "| Model | " + " | ".join(LEVEL2_HEAD) + " | |", "|---|---|" + "---:|" * 4 + "---|"]
    recs = []
    for m in sort_present(models, {k[1] for k in speed if k[0] == g}):
        name = models[m]["name"].replace(" ", "&nbsp;")
        lines.append(level2_row(f"[{name}](../models/{m}.md)", speed[(g, m)], f"../runs/{g}/{m}.md"))
        recs += [r for c in speed[(g, m)].values() for r in c.values()]
    measured = repos(s[0] for m in models if (g, m) in speed for s in speed[(g, m)])
    return "\n".join(lines + ([""] + [f"Weights from {measured}."] if measured else []) + ["", footer(recs), ""])


def page_model(m, gpus, models, speed):
    info = models[m]
    present = sort_present(gpus, {k[0] for k in speed if k[1] == m})
    lines = [f"# {info['name']}", "",
             f"[`{info['hf']}`](https://huggingface.co/{info['hf']}) · {info['family']}, {info['params']} · "
             "[all GPUs and models](../README.md)", "",
             *[line for p in info.get("about", []) for line in (p, "")],
             (f"Measured with {measured}. " if (measured := repos(s[0] for g in present for s in speed[(g, m)]))
              else "") + "Fine-tunes and other checkpoints of the same architecture run the same way.", "",
             "Tokens per second, each column at its best setting: one stream, all streams (superscript = "
             "concurrent streams), prefill of a 24K-token prompt, one stream after it.", "",
             "| GPU | " + " | ".join(LEVEL2_HEAD) + " | |", "|---|---|" + "---:|" * 4 + "---|"]
    recs = []
    for g in present:
        lines.append(level2_row(gpu_short(g, gpus[g], "../", full=True), speed[(g, m)], f"../runs/{g}/{m}.md"))
        recs += [r for c in speed[(g, m)].values() for r in c.values()]
    return "\n".join(lines + ["", footer(recs), ""])


# --- launch optimums: the fastest measured command per model, GPU and workload (#1316) -------------

LAUNCH_WORKLOADS = (("One chat", best_single), ("Busy server", best_multi),
                    ("Long prompt", lambda settings: (best_long(settings)[1], None)))


def page_launch(gpus, models, speed):
    lines = ["# How to launch each model", "",
             "The fastest measured command for each model on each GPU, by workload: one chat at a time, a "
             "server under many concurrent requests (superscript = requests), and decode after a long "
             "prompt (its prompt set, about 20-23 thousand tokens). A command without `--spec` runs `--spec auto`, "
             "as measured; `--spec none` or a fixed depth measured fastest of the "
             "settings tried there. `--with-drafters` appears where the setting drafts with a separate "
             "download (DFlash, DFlash2, the Gemma 4 assistant, Nemotron's MTP file); MTP inside the model "
             "(Qwen3.5 to Qwen4) needs none ([what it fetches](../serving.md#separate-drafters)). "
             "Generated from the measurements ([all GPUs and models](README.md)).", ""]
    rows, recs, plain_long = [], [], []
    for m in sort_present(models, {k[1] for k in speed}):
        present = sort_present(gpus, {k[0] for k in speed if k[1] == m})
        rows += [f"## {models[m]['name']}", "", "| GPU | Workload | Command | tok/s |", "|---|---|---|---:|"]
        long_specs, chat_spec = [], False
        for g in present:
            for name, best in LAUNCH_WORKLOADS:
                r = best(speed[(g, m)])[0]
                if r is None:
                    continue
                recs.append(r)
                c = r["concurrency"] if name == "Busy server" else 1
                long = name == "Long prompt"
                if name == "One chat":
                    chat_spec |= r.get("spec") not in ("none", "", None)
                if long:
                    name = f"Long prompt ({prompt_k(r)}K)"
                    long_specs.append(r.get("spec") in ("none", "", None))
                shown = fmt(r["value"]) + (f"<sup>{c}</sup>" if c > 1 else "")
                rows.append(f"| {gpu_short(g, gpus[g], '')} | {name} | `{command(r, c, context=long)}` | {shown} |")
        rows.append("")
        if chat_spec and long_specs and all(long_specs):
            plain_long.append(models[m]["name"])
    if plain_long:  # computed from the rows: a drafter that pays for chats but not past a long prompt
        lines += [f"After a long prompt, {', '.join(plain_long)} decoded fastest without speculation on "
                  "every GPU measured: start with `--spec none` for long prompts.", ""]
    return "\n".join(lines + rows + [stamp(recs, ""), ""])


# --- level 3: one GPU x one model -----------------------------------------------------------------

class Notes:
    """Footnotes of a page: mark(text) returns the marker to append to a cell, lines() the list below."""
    SIGNS = "‡§¶*"

    def __init__(self):
        self.texts = []

    def mark(self, text):
        if not text:
            return ""
        if text not in self.texts:
            self.texts.append(text)
        return self.SIGNS[self.texts.index(text) % len(self.SIGNS)]

    def lines(self):
        return ["", *[f"{self.SIGNS[i % len(self.SIGNS)]} {t}" for i, t in enumerate(self.texts)]]             if self.texts else []


def page_run(g, m, gpus, models, speed, groups, quality):
    settings = speed[(g, m)]
    gi, mi = gpus[g], models[m]
    lines = [f"# {mi['name']} on the {gi['name']}", "",
             f"[{gi['name']}](../../gpus/{g}.md) · [{mi['name']}](../../models/{m}.md) · "
             "[all GPUs and models](../../README.md)", ""]
    s1, set1 = best_single(settings)
    sm, setm = best_multi(settings)
    if s1 or sm:
        lines += ["## Best launch", ""]
        if s1:
            lines += [f"One stream, {fmt(s1['value'])} tok/s:", "", "```bash", command(s1, 1), "```", ""]
        if sm:
            lines += [f"{sm['concurrency']} concurrent chats, {fmt(sm['value'])} tok/s over all streams:", "",
                      "```bash", command(sm, sm["concurrency"]), "```", ""]
    order = {"prefill": 0, "long": 1, "chat": 2}
    cells = sorted({c for s in settings.values() for c in s}, key=lambda c: (order[c[0]], c[1]))
    head = {"prefill": "Prefill {}K", "long": "Decode @{}K", "chat": "C={}"}
    lines += ["## Every setting measured", "",
              "Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* "
              "concurrent short chats, all streams together.", "",
              "| Weights | Speculation | KV | Activations | " + " | ".join(head[c[0]].format(c[1]) for c in cells)
              + " | Measured |",
              "|---|---|---|---|" + "---:|" * len(cells) + "---|"]
    notes = Notes()
    for s in sorted(settings):
        recs = settings[s].values()
        lines.append("| " + " | ".join([weights(s[0], link=False), s[1], kv_label(s[2], recs), s[3]]
                                        + [fmt(settings[s][c]["value"]) + notes.mark(settings[s][c].get("note"))
                                           if c in settings[s] else "–" for c in cells]
                                        + [max(day(r) for r in recs)]) + " |")
    lines += notes.lines()
    against = perf_compare.pair_section(g, m, groups, "../../")
    if against:
        lines += ["", *against]
    q = quality.get((g, m), [])
    if q:
        lines += ["", "## Quality", ""]
        ppl = [r for r in q if r["metric"] in ("perplexity", "kld")]
        if ppl:
            # One row per weights and --activations mode: its perplexity, how far its token
            # distributions move from the reference mode's (exact), and llama.cpp's perplexity
            # on the same file where measured.
            by = defaultdict(dict)
            for r in ppl:
                kind = r["metric"] if r["engine"] == OURS else r["engine"]
                by[(quant(r["recipe"]), r.get("activations", "fast"))][kind] = r
            with_ref = any("llama.cpp" in d for d in by.values())
            refs_of = sorted({r.get("reference", "exact") for r in ppl if r["metric"] == "kld"})
            ref_name = refs_of[0] if refs_of else "exact"
            corpus = sorted({r.get("corpus") for r in ppl if r.get("corpus")})
            def speed_of(w, mode, cell):  # the fastest measured setting of these weights in this mode
                vals = [c[cell]["value"] for s, c in settings.items() if quant(s[0]) == w and s[3] == mode and cell in c]
                return fmt(max(vals)) if vals else "–"

            lines += [f"What each `--activations` mode gives: its speed (the fastest setting measured in it), "
                      f"perplexity (lower is better) on {', '.join(f'`{c}`' for c in corpus) or 'the fixed corpus'}, "
                      f"and how far it moves the next-token distribution from `{ref_name}`: mean KL divergence and "
                      f"the share of positions with the same top token.", "",
                      "| Weights | Mode | One stream tok/s | Prefill tok/s | Perplexity | KL from " + ref_name
                      + " | Same top token |" + (" llama.cpp |" if with_ref else "") + " Measured |",
                      "|---|---|---:|---:|---:|---:|---:|" + ("---:|" if with_ref else "") + "---|"]
            order = {"exact": 0, "fast": 1, "int8": 2}

            def same(a, b):  # two modes that ran the same kernels: every quality number identical
                return all(a.get(x, {}).get("value") == b.get(x, {}).get("value") for x in ("perplexity", "kld"))

            names = {}
            for (w, mode) in list(by):  # int8 differs from fast only on weights fast keeps in 16 bits
                if mode == "int8" and (w, "fast") in by and same(by[(w, "int8")], by[(w, "fast")]):
                    del by[(w, "int8")]
                    names[(w, "fast")] = "fast = int8"
            for (w, mode), d in sorted(by.items(), key=lambda x: (x[0][0], order.get(x[0][1], 9))):
                p, k, o = d.get("perplexity"), d.get("kld"), d.get("llama.cpp")
                pk = max((k for k in {c for s in settings.values() for c in s} if k[0] == "prefill"), default=None)
                row = [w, names.get((w, mode), mode), speed_of(w, mode, ("chat", 1)), speed_of(w, mode, pk) if pk else "–",
                       f"{p['value']:.4f}" if p else "–",
                       "reference" if mode == ref_name else (f"{k['value']:.5f}" if k else "–"),
                       "" if mode == ref_name else (f"{k['top1_agreement'] * 100:.2f} %" if k else "–")]
                if with_ref:
                    row.append(f"{o['value']:.4f}" if o else "–")
                row.append(max(day(r) for r in d.values()))
                lines.append("| " + " | ".join(row) + " |")
            if names:
                lines += ["", "**fast = int8**: on these weights `fast` already runs 8-bit activations, so `int8` "
                          "takes the same kernels and gives the same numbers."]
            lines.append("")
        spec = [r for r in q if r["metric"] in ("acceptance", "greedy_match")]
        if spec:
            lines += ["Speculation: the share of drafted tokens accepted, and whether greedy output with it is "
                      "identical to plain decoding.", "",
                      "| Weights | Speculation | Accepted | Greedy output identical | Measured |", "|---|---|---:|---|---|"]
            by = defaultdict(dict)
            for r in spec:
                by[(quant(r["recipe"]), spec_label(r))][r["metric"]] = r
            for (w, sp), d in sorted(by.items()):
                acc = f"{d['acceptance']['value'] * 100:.0f} %" if "acceptance" in d else "–"
                gm = ("yes" if d["greedy_match"]["value"] >= 1 else f"{d['greedy_match']['value'] * 100:.0f} % of prompts") \
                    if "greedy_match" in d else "–"
                lines.append(f"| {w} | {sp} | {acc} | {gm} | {max(day(r) for r in d.values())} |")
    recs = [r for c in settings.values() for r in c.values()]
    lines += ["", "## Measurement", ""]
    mach = sorted({json.dumps(r["machine"], sort_keys=True) for r in recs})
    for mj in mach:
        mm = json.loads(mj)
        w = mm.get("power_limit_w")
        parts = [f"driver {mm.get('driver') or '?'}"] + ([f"CUDA {mm['cuda']}"] if mm.get("cuda") else [])             + ([f"power limit {w:g} W"] if w else [])
        lines.append(f"- {mm['gpu_name']}: {', '.join(parts)}.")
    versions = sorted({r["version"] for r in recs if r.get("version")})
    if versions:
        lines.append(f"- NInferno {', '.join(versions)}.")
    lines.append("- How each number is taken: [methodology](../../methodology.md).")
    flags = sorted({r["flags"] for r in recs if r.get("flags")})
    if flags:
        lines += ["", "Server flags of the measured settings:", "", "```", *flags, "```"]
    return "\n".join(lines + [""])


# --- output -------------------------------------------------------------------------------------

def replace_block(text, name, body, problems):
    begin, end = MARKERS[name]
    if begin not in text or end not in text:
        problems.append(f"README.md: no {begin} ... {end} block")
        return text
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{begin}\n" + "\n".join(body) + (f"\n{end}" if body else end) + tail


def render():
    gpus, models, rows, problems = load()
    speed, quality = collect(rows)
    compare_rows, compare_problems = perf_compare.load(DATA / "compare.jsonl", gpus, models)
    problems += compare_problems
    pages, groups = perf_compare.pages(OUT, compare_rows, gpus, models,
                                       {k[0] for k in speed}, {k[1] for k in speed})
    pages[OUT / "README.md"] = page_index(gpus, models, speed, groups)
    pages[OUT / "launch.md"] = page_launch(gpus, models, speed)
    for g in {k[0] for k in speed}:
        pages[OUT / "gpus" / f"{g}.md"] = page_gpu(g, gpus, models, speed)
    for m in {k[1] for k in speed}:
        pages[OUT / "models" / f"{m}.md"] = page_model(m, gpus, models, speed)
    for g, m in speed:
        pages[OUT / "runs" / g / f"{m}.md"] = page_run(g, m, gpus, models, speed, groups, quality)
    text = README.read_text(encoding="utf-8")
    for name, body in readme_blocks(gpus, models, speed, groups).items():
        text = replace_block(text, name, body, problems)
    pages[README] = text
    return pages, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail when a page differs from the data")
    args = ap.parse_args()
    pages, problems = render()
    for p in problems:
        print(p, file=sys.stderr)
    stale = []
    for path, text in sorted(pages.items()):
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        if old == text:
            continue
        stale.append(path)
        if args.check:
            sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), text.splitlines(True),
                                                       str(path.relative_to(ROOT)), "generated"))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    # Pages the data no longer has go too.
    orphans = [f for d in ("gpus", "models", "runs", "compare") for f in sorted((OUT / d).rglob("*.md"))
               if f not in pages]
    for f in orphans:
        if args.check:
            print(f"{f.relative_to(ROOT)}: no data left for this page")
        else:
            f.unlink()
    stale += orphans
    if args.check:
        sys.exit(1 if stale or problems else 0)
    print(f"{len(pages)} pages, {len(stale)} written, {len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
