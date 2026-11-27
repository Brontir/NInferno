"""Strict engine comparisons for the performance pages (docs/performance/compare/).

Input: docs/performance/data/compare.jsonl, one measurement per line in perf_matrix.py's row format, of
NInferno and of other engines (llama.cpp, ik_llama.cpp, Ollama, vLLM, SGLang, ninfer-all) on the lab's
GPUs. A row also carries `weights` (the file's identity: "org/repo@revision file sha256:...") and
`tokens` (each request's prompt and completion token counts).

Rows are compared only inside a group of identical inputs:
  GPU, weights file, speculation and its depth, KV-cache width (16, 8 or 4 bits: F16 and BF16 alike),
  measurement, concurrency, prompt set and prefill batch.
A group is shown only when every engine in it saw the same prompt token counts and wrote exactly the
row's out_tokens for every request; any other group is listed as not comparable, with the reason.

A second, looser level ("same weight width") compares one model's different weight formats of the same
nominal width (a GGUF Q4 against AWQ 4-bit or NVFP4, Q8_0 against FP8), everything else as strict.

Ratios are NInferno's tokens per second over the other engine's: above 1, NInferno is faster.
"""
from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict

OURS = "ninferno"
ENGINES = {  # display name, project link; the order of the columns
    "ninferno": ("NInferno", "https://github.com/Brontir/NInferno"),
    "llama.cpp": ("llama.cpp", "https://github.com/ggml-org/llama.cpp"),
    "ik_llama.cpp": ("ik_llama.cpp", "https://github.com/ikawrakow/ik_llama.cpp"),
    "ollama": ("Ollama", "https://github.com/ollama/ollama"),
    "vllm": ("vLLM", "https://github.com/vllm-project/vllm"),
    "sglang": ("SGLang", "https://github.com/sgl-project/sglang"),
    "ninfer-all": ("ninfer-all", "https://github.com/iamwavecut/ninfer-all"),
}
MEASUREMENTS = ["prefill", "decode", "c1", "c4", "c8"]
HEAD = {"prefill": "Prefill 24K", "decode": "Decode @24K", "c1": "C=1", "c4": "C=4", "c8": "C=8"}
KV_BITS = {"f16": 16, "bf16": 16, "auto": 16, "fp8": 8, "fp8_e4m3": 8, "f8_e4m3": 8, "int8": 8, "q8_0": 8,
           "q4_0": 4, "nvfp4": 4}
REQUIRED = ("machine", "model", "engine", "weights", "metric", "value", "date", "tokens", "flags")


# --- what a row ran with ------------------------------------------------------------------------

def batch(r):
    """The prefill batch, from the server flags: llama.cpp's -ub, NInferno's --prefill-chunk, Ollama's
    num_batch, vLLM's --max-num-batched-tokens, SGLang's --chunked-prefill-size; None when unset."""
    for pattern in (r"-ub (\d+)", r"--prefill-chunk (\d+)", r"num_batch=(\d+)", r"--max-num-batched-tokens (\d+)",
                    r"--chunked-prefill-size (\d+)"):
        m = re.search(pattern, r["flags"])
        if m:
            return int(m.group(1))
    return None


def kv_format(r):
    """The KV-cache format the server ran, from its flags (vLLM and SGLang: auto follows --dtype)."""
    flags = r["flags"]
    for pattern in (r"-ctk (\S+)", r"--kv-dtype (\S+)", r"OLLAMA_KV_CACHE_TYPE=(\S+)", r"--kv-cache-dtype (\S+)"):
        m = re.search(pattern, flags)
        if m:
            fmt = m.group(1)
            if fmt == "auto" and "--dtype bfloat16" in flags:
                return "bf16"
            return fmt
    return r.get("kv")


def kv_bits(r):
    return KV_BITS.get(kv_format(r))


def weight_bits(r):
    """The weights' nominal width from the quantization label or checkpoint format of the recipe."""
    text = f"{r['weights']} {r.get('recipe', '')}".upper()
    for pattern, bits in ((r"Q8_|FP8|INT8|MXFP8", 8), (r"Q6_", 6), (r"Q5_", 5),
                          (r"Q4_|IQ4_|AWQ|GPTQ|NVFP4|MXFP4|INT4", 4), (r"Q3_|IQ3_", 3), (r"Q2_|IQ2_", 2),
                          (r"IQ1_", 1)):
        if re.search(pattern, text):
            return bits
    return None


def measurement(r):
    """prefill | decode (one stream after the long prompts) | c1, c4, c8 (short chats, all streams)."""
    if r["metric"] == "decode_aggregate":
        return f"c{r['concurrency']}"
    return r["metric"]


def file_label(r):
    """The weights file's name, or the repository's for a checkpoint of several files."""
    repo_rev, *rest = r["weights"].split(" ")
    name = rest[0] if rest and not rest[0].startswith("sha256:") else repo_rev.split("@")[0].split("/")[-1]
    return name.removesuffix(".gguf")


def repo_of(r):
    return r["weights"].split("@")[0]


def spec_text(spec, draft):
    return "off" if spec in (None, "", "none") else f"{spec} ×{draft}" if draft else spec


# --- groups -------------------------------------------------------------------------------------

class Group:
    """One comparison: the rows of every engine measured with identical inputs."""

    def __init__(self, key, rows):
        self.key = key
        self.gpu, self.model, self.weights, self.spec, self.draft, self.kv, self.what, self.prompt_set, \
            self.batch = key
        self.rows = rows  # engine -> row
        self.reason = self._check()

    def _check(self):
        prompts = {e: json.dumps(r["tokens"].get("prompt")) for e, r in self.rows.items()}
        if len(set(prompts.values())) > 1:
            return "the engines' prompt token counts differ (their chat templates render it differently)"
        short = []
        for e, r in sorted(self.rows.items()):
            want = r.get("out_tokens", 512)
            got = r["tokens"].get("completion") or []
            n = sum(1 for c in got if c != want)
            if n:
                short.append(f"{ENGINES.get(e, (e,))[0]} ended {n} of {len(got)} answers before {want} tokens")
        return "; ".join(short)

    @property
    def valid(self):
        return not self.reason and len(self.rows) > 1

    def ratio(self, engine):
        """NInferno's value over this engine's, None without both."""
        ours, theirs = self.rows.get(OURS), self.rows.get(engine)
        if not ours or not theirs or not theirs["value"]:
            return None
        return ours["value"] / theirs["value"]

    def label(self):
        return HEAD[self.what] + (" long answers" if (self.prompt_set or "").endswith("_long") else "")


def strict_groups(rows):
    by = defaultdict(dict)
    for r in rows:
        key = (r["_gpu"], r["_model"], r["weights"], r.get("spec") or "none", r.get("draft_tokens"), kv_bits(r),
               measurement(r), r.get("prompt_set"), batch(r))
        old = by[key].get(r["engine"])
        if old is None or old["date"] <= r["date"]:  # a re-measurement replaces the earlier row
            by[key][r["engine"]] = r
    return [Group(k, v) for k, v in by.items()]


def width_groups(rows):
    """The second level: one model, one weight width, several weight files; one row per (engine, file)."""
    by = defaultdict(dict)
    for r in rows:
        key = (r["_gpu"], r["_model"], weight_bits(r), r.get("spec") or "none", r.get("draft_tokens"), kv_bits(r),
               measurement(r), r.get("prompt_set"), batch(r))
        slot = (r["engine"], r["weights"])
        old = by[key].get(slot)
        if old is None or old["date"] <= r["date"]:
            by[key][slot] = r
    out = []
    for key, cells in by.items():
        if len({w for _, w in cells}) < 2 or key[2] is None:
            continue
        prompts = {json.dumps(r["tokens"].get("prompt")) for r in cells.values()}
        full = all(c == r.get("out_tokens", 512) for r in cells.values() for c in r["tokens"].get("completion") or [0])
        if len(prompts) == 1 and full:
            out.append((key, cells))
    return out


# --- loading ------------------------------------------------------------------------------------

def load(path, gpus, models):
    """(rows, problems): compare.jsonl's rows with _gpu and _model resolved."""
    by_name = {n: g for g, info in gpus.items() for n in info["match"]}
    by_hf = {info["hf"].lower(): m for m, info in models.items()}
    rows, problems = [], []
    if not path.exists():
        return rows, problems
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        missing = [k for k in REQUIRED if k not in r]
        gpu = by_name.get(r.get("machine", {}).get("gpu_name"))
        if missing:
            problems.append(f"compare.jsonl:{n}: missing {missing}")
        elif gpu is None:
            problems.append(f"compare.jsonl:{n}: no gpus.json entry matches {r['machine'].get('gpu_name')!r}")
        elif r["model"].lower() not in by_hf:
            problems.append(f"compare.jsonl:{n}: no models.json entry for {r['model']!r}")
        elif r["engine"] not in ENGINES:
            problems.append(f"compare.jsonl:{n}: unknown engine {r['engine']!r}")
        elif r["metric"] not in ("prefill", "decode", "decode_aggregate"):
            problems.append(f"compare.jsonl:{n}: unknown metric {r['metric']!r}")
        else:
            r["_gpu"], r["_model"] = gpu, by_hf[r["model"].lower()]
            rows.append(r)
    return rows, problems


# --- formatting ---------------------------------------------------------------------------------

def fmt(v):
    return "–" if v is None else f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def times(x):
    """A ratio: ×1.40; bold when NInferno is slower, so the losses stand out."""
    return f"**×{x:.2f}**" if x < 1 else f"×{x:.2f}"


def engine_link(e, base):
    return f"[{ENGINES[e][0]}]({base}engines/{e}.md)" if e != OURS else ENGINES[e][0]


def order(keys, ordered):
    return [k for k in ordered if k in keys]


def versions(rows):
    """{engine: sorted versions} over these rows."""
    out = defaultdict(set)
    for r in rows:
        out[r["engine"]].add(r.get("version") or "?")
    return {e: sorted(v) for e, v in out.items()}


def span(rows):
    days = sorted({r["date"][:10] for r in rows})
    return days[0] if len(days) == 1 else f"{days[0]} – {days[-1]}"


def stats(ratios):
    """"×1.12 (0.85–1.60) · 14/16": median, range, groups NInferno wins of all."""
    if not ratios:
        return "–"
    med, lo, hi = statistics.median(ratios), min(ratios), max(ratios)
    wins = sum(1 for x in ratios if x > 1)
    rng = f" ({lo:.2f}–{hi:.2f})" if len(ratios) > 1 else ""
    return f"{times(med)}{rng} · {wins}/{len(ratios)}"


RULES = [
    "Every engine of a comparison runs the **same weights file** (repository, revision and sha256), the same "
    "**speculation method and depth** (MTP ×3 against MTP ×3, none against none), the same **KV-cache width** "
    "(16 bits: F16 or BF16 by the engine; 8 against 8, 4 against 4), the same **prefill batch** (2048 tokens: "
    "llama.cpp `-b/-ub`, NInferno `--prefill-chunk`, vLLM `--max-num-batched-tokens`, SGLang "
    "`--chunked-prefill-size`, Ollama `num_batch`), one server slot per stream, the same context (32768 for "
    "one stream, 8192 per slot for C=4 and C=8) and the same prompts.",
    "Greedy decoding, thinking off (`enable_thinking: false`), one untimed warm-up, every answer exactly 512 "
    "tokens (`ignore_eos`). Ollama cannot ignore its stop tokens: its groups use the long-answer chat prompts "
    "(each asks for at least 1500 words) for every engine of the group.",
    "A comparison is shown only when every engine's prompt token counts are identical and every answer is 512 "
    "tokens long; the others are listed as not comparable, with the reason. What an engine does inside "
    "(kernels, activation precision, CUDA graphs, prefix caching, memory fractions) is its own.",
    "Ratio = NInferno's tokens per second over the other engine's: above 1 NInferno is faster; **bold**, "
    "slower. A combination that does not fit an engine on a GPU (out of memory, unsupported format) has no row.",
]


def rules(base):
    return [f"- {t}" for t in RULES] + [f"- Protocol and measurements: [methodology]({base}methodology.md)."]


def version_lines(rows):
    vs = versions(rows)
    return ["| Engine | Version |", "|---|---|"] + [
        f"| [{ENGINES[e][0]}]({ENGINES[e][1]}) | {', '.join(f'`{v}`' for v in vs[e])} |" for e in order(vs, ENGINES)]


# --- pages --------------------------------------------------------------------------------------

def summary_table(groups, base, engines=None):
    """Rows (engine, speculation), columns the five measurements, cells median (range) · wins/total."""
    cells = defaultdict(list)
    for g in groups:
        if not g.valid:
            continue
        for e in g.rows:
            if e != OURS and (x := g.ratio(e)) is not None:
                cells[(e, spec_text(g.spec, g.draft), g.what)].append(x)
    present = {(e, s) for e, s, _ in cells}
    lines = ["| Against | Speculation | " + " | ".join(HEAD[w] for w in MEASUREMENTS) + " |",
             "|---|---|" + "---:|" * len(MEASUREMENTS)]
    for e in order({e for e, _ in present}, ENGINES):
        if engines and e not in engines:
            continue
        for s in sorted({s for x, s in present if x == e}, key=lambda s: (s != "off", s)):
            lines.append(f"| {engine_link(e, base)} | {s} | "
                         + " | ".join(stats(cells.get((e, s, w), [])) for w in MEASUREMENTS) + " |")
    return lines if len(lines) > 2 else []


def group_table(gs, base):
    """One weights file, speculation and KV width: rows the measurements, columns the engines."""
    engines = order({e for g in gs for e in g.rows}, ENGINES)
    lines = ["| Measurement | " + " | ".join(engine_link(e, base) for e in engines) + " |",
             "|---|" + "---:|" * len(engines)]
    for g in sorted(gs, key=lambda g: (MEASUREMENTS.index(g.what), g.prompt_set or "")):
        row = []
        for e in engines:
            r = g.rows.get(e)
            if r is None:
                row.append("")
            elif e == OURS or g.ratio(e) is None:
                row.append(fmt(r["value"]))
            else:
                row.append(f"{fmt(r['value'])} {times(g.ratio(e))}")
        lines.append(f"| {g.label()} | " + " | ".join(row) + " |")
    return lines


def tables(groups, base):
    """One table per weights file, speculation and KV width of these (comparable) groups."""
    lines = []
    by = defaultdict(list)
    for g in groups:
        by[(g.weights, g.spec, g.draft, g.kv, g.batch)].append(g)
    for (_, spec, draft, kv, _), gs in sorted(by.items(), key=lambda x: (x[0][0], x[0][1] != "none", str(x[0][2]))):
        r = next(iter(gs[0].rows.values()))
        lines += [f"**{file_label(r)}** ([`{repo_of(r)}`](https://huggingface.co/{repo_of(r)})) · speculation "
                  f"{spec_text(spec, draft)} · KV {kv} bits", "", *group_table(gs, base), ""]
    return lines


def sections(groups, base, by_gpu, gpus, models):
    """The detail of a GPU's or a model's page: one heading per model (or GPU), one table per weights
    file, speculation and KV width; the groups that are not comparable after it."""
    lines, bad = [], []
    outer = (lambda g: g.model) if by_gpu else (lambda g: g.gpu)
    names = (lambda k: models[k]["name"]) if by_gpu else (lambda k: gpus[k]["name"])
    link = (lambda k: f"{base}models/{k}.md") if by_gpu else (lambda k: f"{base}gpus/{k}.md")
    for k in order({outer(g) for g in groups}, models if by_gpu else gpus):
        mine = [g for g in groups if outer(g) == k]
        ok = [g for g in mine if g.valid]
        bad += [g for g in mine if not g.valid and len(g.rows) > 1]
        if not ok:
            continue
        lines += [f"## [{names(k)}]({link(k)})", "", *tables(ok, base)]
    if bad:
        lines += ["## Not comparable", "",
                  "Measured, but the inputs or outputs differed, so no ratio is given:", ""]
        for g in sorted(bad, key=lambda g: (g.gpu, g.model, g.weights, g.spec, MEASUREMENTS.index(g.what))):
            r = next(iter(g.rows.values()))
            where = models[g.model]["name"] if by_gpu else gpus[g.gpu]["name"]
            lines.append(f"- {where}, {file_label(r)}, speculation {spec_text(g.spec, g.draft)}, {g.label()}: "
                         f"{g.reason}.")
        lines.append("")
    return lines


def losses(groups, gpus, models, base):
    rows = []
    for g in groups:
        if not g.valid:
            continue
        for e in g.rows:
            x = g.ratio(e) if e != OURS else None
            if x is not None and x < 1:
                rows.append((x, g, e))
    if not rows:
        return []
    lines = ["| Ratio | Against | GPU | Model | Weights | Speculation | Measurement | NInferno | Other |",
             "|---:|---|---|---|---|---|---|---:|---:|"]
    for x, g, e in sorted(rows, key=lambda t: t[0]):
        r = g.rows[e]
        lines.append(f"| {times(x)} | {engine_link(e, base)} | [{gpus[g.gpu]['name']}]({base}gpus/{g.gpu}.md) | "
                     f"[{models[g.model]['name']}]({base}models/{g.model}.md) | {file_label(r)} | "
                     f"{spec_text(g.spec, g.draft)} | {g.label()} | {fmt(g.rows[OURS]['value'])} | {fmt(r['value'])} |")
    return lines


def per_gpu_matrix(groups, gpus, base):
    """GPU rows x engine columns: the median ratio over every comparison on that GPU (count)."""
    cells = defaultdict(list)
    for g in groups:
        if g.valid:
            for e in g.rows:
                if e != OURS and (x := g.ratio(e)) is not None:
                    cells[(g.gpu, e)].append(x)
    engines = order({e for _, e in cells}, ENGINES)
    lines = ["| GPU | " + " | ".join(engine_link(e, base) for e in engines) + " |", "|---|" + "---:|" * len(engines)]
    for gpu in order({k for k, _ in cells}, gpus):
        lines.append(f"| [{gpus[gpu]['name']}]({base}gpus/{gpu}.md) | " + " | ".join(
            f"{times(statistics.median(cells[(gpu, e)]))} ({len(cells[(gpu, e)])})" if (gpu, e) in cells else ""
            for e in engines) + " |")
    return lines


def page_index(groups, rows, gpus, models):
    n = sum(1 for g in groups if g.valid)
    bad = sum(1 for g in groups if not g.valid and len(g.rows) > 1)
    lines = ["# NInferno against other engines", "",
             "[All GPUs and models](../README.md) · strict comparisons on identical inputs, measured "
             f"{span(rows)}.", "", *rules("../"), "",
             f"{n} comparisons, {bad} measured but not comparable.", "",
             "## Summary", "",
             "Each cell: the median ratio over all comparisons of that measurement, the lowest and highest, and how "
             "many NInferno wins of all.", "", *summary_table(groups, ""), "",
             "## By GPU", "", "Median ratio over every comparison on the GPU (number of comparisons).", "",
             *per_gpu_matrix(groups, gpus, ""), ""]
    lost = losses(groups, gpus, models, "")
    if lost:
        lines += ["## Where NInferno is slower", "", *lost, ""]
    lines += ["## Engines", "", *version_lines(rows), ""]
    return "\n".join(lines)


def page_gpu(gpu, groups, rows, gpus, models, own_page):
    info = gpus[gpu]
    mine = [g for g in groups if g.gpu == gpu]
    own = f" · [NInferno on this GPU](../../gpus/{gpu}.md)" if own_page else ""
    lines = [f"# {info['name']}: NInferno against other engines", "",
             f"{info['chip']}, sm_{info['sm']}, {info['vram_gb']} GB · [all comparisons](../README.md){own}", "",
             "Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, "
             "**bold** slower). Inputs identical within a table ([rules](../README.md)).", "",
             *summary_table(mine, "../"), "", *sections(mine, "../", True, gpus, models),
             f"<sub>Measured {span([r for r in rows if r['_gpu'] == gpu])} · "
             "[methodology](../../methodology.md)</sub>", ""]
    return "\n".join(lines)


def page_model(model, groups, rows, gpus, models, own_page):
    info = models[model]
    mine = [g for g in groups if g.model == model]
    own = f" · [NInferno with this model](../../models/{model}.md)" if own_page else ""
    lines = [f"# {info['name']}: NInferno against other engines", "",
             f"[`{info['hf']}`](https://huggingface.co/{info['hf']}) · [all comparisons](../README.md){own}", "",
             "Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, "
             "**bold** slower). Inputs identical within a table ([rules](../README.md)).", "",
             *summary_table(mine, "../"), "", *sections(mine, "../", False, gpus, models)]
    width = [(k, c) for k, c in width_groups([r for r in rows if r["_model"] == model])]
    if width:
        lines += ["## Same weight width, different formats", "",
                  "A looser comparison: the same model in different weight formats of one nominal width (a GGUF "
                  "Q4 against AWQ 4-bit or NVFP4), everything else as above. The formats differ in what they "
                  "keep, so these ratios also measure the format.", "",
                  "| GPU | Width | Speculation | Measurement | Engine and weights: tok/s |", "|---|---:|---|---|---|"]
        for key, cells in sorted(width, key=lambda kc: (list(gpus).index(kc[0][0]), str(kc[0][2]), kc[0][3],
                                                         MEASUREMENTS.index(kc[0][6]))):
            gpu, _, bits, spec, draft, _, what, pset, _ = key
            label = HEAD[what] + (" long answers" if (pset or "").endswith("_long") else "")
            ranked = sorted(cells.items(), key=lambda x: (list(ENGINES).index(x[0][0]), x[0][1]))
            vals = "; ".join(f"{ENGINES[e][0]} {file_label(r)} {fmt(r['value'])}" for (e, _), r in ranked)
            lines.append(f"| {gpus[gpu]['name']} | {bits} | {spec_text(spec, draft)} | {label} | {vals} |")
        lines.append("")
    lines += [f"<sub>Measured {span([r for r in rows if r['_model'] == model])} · "
              "[methodology](../../methodology.md)</sub>", ""]
    return "\n".join(lines)


def page_engine(engine, groups, rows, gpus, models):
    name, url = ENGINES[engine]
    mine = [g for g in groups if engine in g.rows and OURS in g.rows]
    vs = versions([r for r in rows if r["engine"] == engine])[engine]
    lines = [f"# NInferno against {name}", "",
             f"[{name}]({url}) {', '.join(f'`{v}`' for v in vs)} · [all comparisons](../README.md)", "",
             "Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is "
             "faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).", "",
             *summary_table(mine, "../", engines={engine}), "",
             "| GPU | Model | Weights | Speculation | KV | " + " | ".join(HEAD[w] for w in MEASUREMENTS) + " |",
             "|---|---|---|---|---:|" + "---:|" * len(MEASUREMENTS)]
    rowsof = defaultdict(dict)
    for g in mine:
        if g.valid:
            rowsof[(g.gpu, g.model, g.weights, g.spec, g.draft, g.kv)][g.what] = g
    for key in sorted(rowsof, key=lambda k: (list(gpus).index(k[0]), list(models).index(k[1]), k[2], k[3] != "none")):
        gpu, model, _, spec, draft, kv = key
        d = rowsof[key]
        r = next(iter(next(iter(d.values())).rows.values()))
        lines.append(f"| [{gpus[gpu]['name']}](../gpus/{gpu}.md) | [{models[model]['name']}](../models/{model}.md) | "
                     f"{file_label(r)} | {spec_text(spec, draft)} | {kv} | "
                     + " | ".join(times(d[w].ratio(engine)) if w in d else "" for w in MEASUREMENTS) + " |")
    flags = sorted({r["flags"] for r in rows if r["engine"] == engine})
    lines += ["", f"<sub>Measured {span([r for r in rows if r['engine'] == engine])} · "
              "[methodology](../../methodology.md)</sub>", "",
              "<details><summary>Server flags of every row</summary>", "", "```", *flags, "```", "", "</details>", ""]
    return "\n".join(lines)


def pair_section(gpu, model, groups, base):
    """For a GPU x model run page: this pair's strict comparisons, or nothing."""
    mine = [g for g in groups if g.gpu == gpu and g.model == model and g.valid]
    if not mine:
        return []
    return ["## Against other engines", "",
            f"Tokens per second on identical inputs ([rules]({base}compare/README.md)); beside each other engine, "
            "NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).", "",
            *tables(mine, f"{base}compare/"),
            f"All engines on this GPU: [comparisons]({base}compare/gpus/{gpu}.md)."]


def readme_line(groups, base):
    """The project README's summary: against each engine, the median ratios of one stream and all streams."""
    parts = []
    for e in order({e for g in groups for e in g.rows if e != OURS}, ENGINES):
        one = [x for g in groups if g.valid and g.what == "c1" and (x := g.ratio(e)) is not None]
        many = [x for g in groups if g.valid and g.what in ("c4", "c8") and (x := g.ratio(e)) is not None]
        pre = [x for g in groups if g.valid and g.what == "prefill" and (x := g.ratio(e)) is not None]
        bits = [f"{label} {times(statistics.median(v))}" for label, v in
                (("prefill", pre), ("one stream", one), ("4 and 8 streams", many)) if v]
        if bits:
            parts.append(f"{ENGINES[e][0]} {', '.join(bits)}")
    if not parts:
        return []
    return [f"**Against other engines on the same weights, speculation, KV width and batch** (median of "
            f"NInferno's ratio): {'; '.join(parts)} ([details]({base}compare/README.md))."]


def pages(out, rows, gpus, models, own_pages):
    """({path: text} of every comparison page, the groups); own_pages: the GPU and model slugs that have
    NInferno's own pages (docs/performance/gpus, models), which the comparison pages link."""
    groups = strict_groups(rows)
    result = {out / "compare" / "README.md": page_index(groups, rows, gpus, models)}
    for gpu in {g.gpu for g in groups if g.valid}:
        result[out / "compare" / "gpus" / f"{gpu}.md"] = page_gpu(gpu, groups, rows, gpus, models, gpu in own_pages)
    for model in {g.model for g in groups if g.valid}:
        result[out / "compare" / "models" / f"{model}.md"] = page_model(model, groups, rows, gpus, models,
                                                                        model in own_pages)
    for e in {e for g in groups if g.valid for e in g.rows if e != OURS}:
        result[out / "compare" / "engines" / f"{e}.md"] = page_engine(e, groups, rows, gpus, models)
    return result, groups
