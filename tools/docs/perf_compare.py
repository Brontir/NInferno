"""Strict engine comparisons for the performance pages (docs/performance/compare/).

Input: docs/performance/data/compare.jsonl, one measurement per line in perf_matrix.py's row format, of
NInferno and of other engines (llama.cpp, ik_llama.cpp, Ollama, vLLM, SGLang, ninfer-all) on the lab's
GPUs. A row also carries `weights` (the file's identity: "org/repo@revision file sha256:...") and
`tokens` (each request's prompt and completion token counts).

Rows are compared only inside a group of identical inputs:
  GPU, weights file, speculation and its depth, KV-cache width (16, 8 or 4 bits: F16 and BF16 alike),
  measurement, concurrency, prompt set, prefill batch, the server's slots and context per slot.
An engine enters a group's comparison only when its
prompt token counts are NInferno's and every answer it wrote is out_tokens long; the engines left out
are listed as not comparable, with the reason.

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
EXACT = "ninferno-exact"
PRESETS = {"exact": EXACT, "int8": "ninferno-int8"}  # NInferno's --activations modes beside its default
BATCH = 2048  # the protocol's prefill batch; L4 groups at 512 are shown apart
# the protocol's context per slot: 32768 for one stream (the 24K prompts), 8192 for C = 4 and 8; groups
# run at a shorter context where a start did not fit (chats only) are shown apart
CONTEXT = {1: 32768, 4: 8192, 8: 8192}
ENGINES = {  # display name, project link; the order of the columns
    "ninferno": ("NInferno", "https://github.com/Brontir/NInferno"),
    # NInferno's quality preset (--activations exact, BF16 KV; the UI's "exact"): its rows are kept apart
    # from the default's, so the two compare with each other and with every engine
    "ninferno-exact": ("NInferno exact", "https://github.com/Brontir/NInferno/blob/master/docs/cli.md"),
    "ninferno-int8": ("NInferno int8", "https://github.com/Brontir/NInferno/blob/master/docs/cli.md"),
    "llama.cpp": ("llama.cpp", "https://github.com/ggml-org/llama.cpp"),
    "ik_llama.cpp": ("ik_llama.cpp", "https://github.com/ikawrakow/ik_llama.cpp"),
    "ollama": ("Ollama", "https://github.com/ollama/ollama"),
    "vllm": ("vLLM", "https://github.com/vllm-project/vllm"),
    "sglang": ("SGLang", "https://github.com/sgl-project/sglang"),
    "ninfer-all": ("ninfer-all", "https://github.com/iamwavecut/ninfer-all"),
    "ninfer": ("NInfer", "https://github.com/Neroued/ninfer"),
}
MEASUREMENTS = ["prefill", "decode", "c1", "c4", "c8"]
HEAD = {"prefill": "Prefill 24K", "decode": "Decode @24K", "c1": "C=1", "c4": "C=4", "c8": "C=8"}
KV_BITS = {"f16": 16, "bf16": 16, "auto": 16, "fp8": 8, "fp8_e4m3": 8, "f8_e4m3": 8, "int8": 8, "q8_0": 8,
           "q4_0": 4, "nvfp4": 4}
REQUIRED = ("machine", "model", "engine", "weights", "metric", "value", "date", "tokens", "flags")


# --- what a row ran with ------------------------------------------------------------------------

def flag(r, *patterns):
    """The first group of the first pattern found in the row's server flags, or None."""
    for pattern in patterns:
        m = re.search(pattern, r["flags"])
        if m:
            return m.group(1)
    return None


def batch(r):
    """The prefill batch: llama.cpp's -ub, NInferno's --prefill-chunk, Ollama's num_batch, vLLM's
    --max-num-batched-tokens, SGLang's --chunked-prefill-size; None when the flags set none."""
    b = flag(r, r"-ub (\d+)", r"--prefill-chunk (\d+)", r"num_batch=(\d+)", r"--max-num-batched-tokens (\d+)",
             r"--chunked-prefill-size (\d+)")
    return int(b) if b else None


def kv_format(r):
    """The KV-cache format the server ran ("k/v" when keys and values differ); vLLM's and SGLang's auto
    follows their --dtype."""
    k = flag(r, r"-ctk (\S+)", r"--kv-dtype (\S+)", r"OLLAMA_KV_CACHE_TYPE=(\S+)", r"--kv-cache-dtype (\S+)")
    v = flag(r, r"-ctv (\S+)")
    if (k is None or k == "auto") and r.get("kv_chosen"):  # the format NInferno's auto took (perf_matrix.py)
        k = r["kv_chosen"]
    if k == "auto" and "--dtype bfloat16" in r["flags"]:
        k = "bf16"
    if v and v != k:
        return f"{k}/{v}"
    return k or r.get("kv")


def kv_bits(r):
    """16, 8 or 4; None for a format without one width (keys and values apart): its rows meet no other."""
    return KV_BITS.get(kv_format(r))


def server_shape(r):
    """(slots, context tokens per slot), from the server flags; llama.cpp's -c is the slots' total."""
    slots = flag(r, r"-np (\d+)", r"--max-concurrency (\d+)", r"--max-num-seqs (\d+)",
                 r"--max-running-requests (\d+)", r"OLLAMA_NUM_PARALLEL=(\d+)")
    total = flag(r, r"(?:^| )-c (\d+)")
    ctx = flag(r, r"--max-context (\d+)", r"--max-model-len (\d+)", r"--context-length (\d+)",
               r"OLLAMA_CONTEXT_LENGTH=(\d+)")
    if total and slots:
        ctx = int(total) // int(slots)
    return (int(slots) if slots else None, int(ctx) if ctx else None)


def weight_bits(r):
    """The weights' nominal width, from the file's name (a GGUF's quantization) or the checkpoint
    repository's name (its format: AWQ-4bit, NVFP4, FP8)."""
    quant = flag(dict(flags=r.get("recipe", "")), r"--quant (\S+)") or ""
    text = f"{file_label(r)} {quant}".upper()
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


def answers_fault(r):
    """Why a row's requests do not qualify, or "": every request needs its prompt and completion token
    counts, and every completion exactly out_tokens long."""
    prompt, completion = r["tokens"].get("prompt") or [], r["tokens"].get("completion") or []
    if not prompt or len(prompt) != len(completion):
        return "has no token counts for every request"
    want = r.get("out_tokens", 512)
    off = sum(1 for c in completion if c != want)
    return f"wrote other than {want} tokens in {off} of {len(completion)} answers" if off else ""


# --- groups -------------------------------------------------------------------------------------

class Group:
    """One comparison: NInferno's row and the other engines' rows measured with identical inputs.

    An engine whose prompt token counts differ from NInferno's or whose answers are not all full length
    is left out of the comparison (`excluded`, with the reason); a fault of NInferno's own row leaves
    the whole group out (`fault`)."""

    def __init__(self, key, rows):
        self.gpu, self.model, self.weights, self.spec, self.draft, self.kv, self.what, self.prompt_set, \
            self.batch, self.shape = key
        self.rows = rows  # engine -> row
        ours = rows.get(OURS)
        self.fault = answers_fault(ours) if ours else ""
        self.excluded = {}
        if ours and not self.fault:
            for e, r in rows.items():
                if e != OURS:
                    why = answers_fault(r) or ("" if r["tokens"]["prompt"] == ours["tokens"]["prompt"] else
                                               "saw other prompt token counts than NInferno (its chat template "
                                               "renders the prompts differently)")
                    if why:
                        self.excluded[e] = why
        self.others = [e for e in in_order(rows, ENGINES) if e != OURS and e not in self.excluded]

    @property
    def comparable(self):
        """NInferno's row is sound and at least one other engine's row compares with it."""
        return OURS in self.rows and not self.fault and bool(self.others)

    @property
    def long_answers(self):
        return (self.prompt_set or "").endswith("_long")

    def ratio_over(self, top, engine):
        """`top`'s value over `engine`'s, both compared in the group (None otherwise)."""
        if top not in self.others or engine not in self.others or not self.rows[engine]["value"]:
            return None
        return self.rows[top]["value"] / self.rows[engine]["value"]

    def ratio(self, engine):
        """NInferno's value over this engine's, None when the engine is not compared here."""
        theirs = self.rows.get(engine)
        if engine not in self.others or not theirs["value"]:
            return None
        return self.rows[OURS]["value"] / theirs["value"]

    def variant(self):
        """What sets the group apart from the default protocol, for a summary row: ", long answers",
        ", KV 8 bits", ", batch 512" ("" for the 16-bit KV, 2048 batch, short answers)."""
        return ((", long answers" if self.long_answers else "") + (f", KV {self.kv} bits" if self.kv != 16 else "")
                + (f", batch {self.batch}" if self.batch != BATCH else "")
                + (f", context {self.context}" if self.context != CONTEXT.get(self.concurrency) else ""))

    @property
    def concurrency(self):
        return int(self.what[1:]) if self.what.startswith("c") else 1

    @property
    def context(self):
        """The context per slot the servers ran with."""
        return self.shape[1]

    @property
    def default(self):
        """The protocol's own setting: 16-bit KV, the 2048 batch, its context per slot."""
        return self.kv == 16 and self.batch == BATCH and self.context == CONTEXT.get(self.concurrency)

    def label(self):
        return (HEAD[self.what] + (" long answers" if self.long_answers else "")
                + (f" (context {self.context})" if self.context != CONTEXT.get(self.concurrency) else ""))


def strict_key(r):
    return (r["_gpu"], r["_model"], r["weights"], r.get("spec") or "none", r.get("draft_tokens"), kv_bits(r),
            measurement(r), r.get("prompt_set"), batch(r), server_shape(r))


def latest(rows, key, slot):
    """{key(r): {slot(r): r}}, a re-measurement replacing the earlier row of its slot."""
    by = defaultdict(dict)
    for r in rows:
        k, s = key(r), slot(r)
        if s not in by[k] or by[k][s]["date"] <= r["date"]:
            by[k][s] = r
    return by


def strict_groups(rows):
    return [Group(k, v) for k, v in latest(rows, strict_key, lambda r: r["engine"]).items()]


def width_groups(rows):
    """The second level: one model and weight width, NInferno's row and other rows on other weight files
    of that width; every row with NInferno's prompt token counts and full-length answers."""
    def key(r):
        k = strict_key(r)
        return k[:2] + (weight_bits(r),) + k[3:]

    out = []
    for k, cells in latest(rows, key, lambda r: (r["engine"], r["weights"])).items():
        ours = [r for (e, _), r in cells.items() if e == OURS]
        if k[2] is None or len(ours) != 1 or answers_fault(ours[0]):
            continue
        sound = {s: r for s, r in cells.items() if not answers_fault(r)
                 and r["tokens"]["prompt"] == ours[0]["tokens"]["prompt"]}
        if len({w for _, w in sound}) > 1:
            out.append((k, sound))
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
            if r["engine"] == OURS and r.get("activations") in PRESETS:
                r["engine"] = PRESETS[r["activations"]]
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


def in_order(keys, ordered):
    """The keys present, in the order of `ordered`."""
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
    """"×1.12 (0.85–1.60) · 14/16": median, range, comparisons NInferno wins (ratio above 1) of all."""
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
    "tokens (`ignore_eos`). Ollama cannot ignore its stop tokens, so it is compared on the long-answer chat "
    "prompts (each asks for at least 1500 words), which NInferno and llama.cpp also run (*long answers*).",
    "An engine enters a comparison only when its prompt token counts are NInferno's and every answer it wrote "
    "is 512 tokens long; the engines left out are listed under *Not comparable*, with the reason. What an "
    "engine does inside (kernels, activation precision, CUDA graphs, prefix caching, memory fractions) is "
    "its own.",
    "Ratio = NInferno's tokens per second over the other engine's: above 1 NInferno is faster; **bold**, "
    "slower. A combination that does not fit an engine on a GPU (out of memory, unsupported format) has no row.",
]


def rules(base):
    return [f"- {t}" for t in RULES] + [f"- Protocol and measurements: [methodology]({base}methodology.md)."]


def version_lines(rows):
    vs = versions(rows)
    return ["| Engine | Version |", "|---|---|"] + [
        f"| [{ENGINES[e][0]}]({ENGINES[e][1]}) | {', '.join(f'`{v}`' for v in vs[e])} |" for e in in_order(vs, ENGINES)]


def ratios_of(groups):
    """[(group, engine, ratio)] of every comparable group's compared engines."""
    return [(g, e, g.ratio(e)) for g in groups if g.comparable for e in g.others]


# NInferno's speculative row of an out-of-the-box pair, chosen before looking at the speeds: the model's
# own MTP head first, else its DFlash drafter, else DFlash2 (the lowest depth measured of that method)
DRAFTING = ("mtp", "dflash", "dflash2")
# the one depth per method the out-of-the-box table reads, named in its text (DRAFTING_RULE)
DRAFT_DEPTH = {"mtp": 3, "dflash": 7, "dflash2": 7}
# engines whose own docs start their server drafting (`--spec ...`): out of the box they draft too, so they
# pair with NInferno at the same method and depth, never with their own plain rows
DRAFTS_BY_DEFAULT = {"ninfer-all", "ninfer"}


def drafting_pairs(groups):
    """Out of the box: [(NInferno's drafting group, the other engine's group, engine, ratio)], NInferno
    decoding with speculation (its default) over another engine as it starts by default: without
    speculation, or for an engine of DRAFTS_BY_DEFAULT with the same method and depth as NInferno. The two
    rows share everything else: GPU, weights file, KV width, measurement, prompt set, prefill batch and
    server shape, at the protocol's own setting; the engine's prompt token counts are NInferno's and every
    answer it wrote is full length."""
    by = defaultdict(list)
    for g in groups:
        by[(g.gpu, g.model, g.weights, g.kv, g.what, g.prompt_set, g.batch, g.shape)].append(g)
    out = []
    for gs in by.values():
        plain = next((g for g in gs if g.spec == "none" and g.default), None)
        drafting = sorted((g for g in gs if g.spec in DRAFTING and g.draft == DRAFT_DEPTH[g.spec] and g.default
                           and OURS in g.rows and not g.fault),
                          key=lambda g: (DRAFTING.index(g.spec), g.draft or 0))
        if not drafting:
            continue
        ours = drafting[0].rows[OURS]
        for e in in_order(plain.rows, ENGINES) if plain else []:
            r = plain.rows[e]
            if (e == OURS or e in PRESETS.values() or e in DRAFTS_BY_DEFAULT or not r["value"] or answers_fault(r)
                    or r["tokens"]["prompt"] != ours["tokens"]["prompt"]):
                continue
            out.append((drafting[0], plain, e, ours["value"] / r["value"]))
        for e in in_order(DRAFTS_BY_DEFAULT, ENGINES):
            same = next((g for g in drafting if e in g.others), None)
            if same:
                out.append((same, same, e, same.ratio(e)))
    return out


# --- pages --------------------------------------------------------------------------------------

def summary_table(groups, base, engine=None):
    """Rows (engine, speculation, prompt set), columns the five measurements, cells median (range) and
    wins; `engine`: that engine's rows only, without the engine column."""
    cells = defaultdict(list)
    for g, e, x in ratios_of(groups):
        if engine in (None, e):
            cells[(e, spec_text(g.spec, g.draft), g.variant(), g.what)].append(x)
    present = sorted({k[:3] for k in cells}, key=lambda k: (list(ENGINES).index(k[0]), k[1] != "off", k[1], k[2]))
    first = [] if engine else ["Against"]
    lines = ["| " + " | ".join(first + ["Speculation"] + [HEAD[w] for w in MEASUREMENTS]) + " |",
             "|" + "---|" * (len(first) + 1) + "---:|" * len(MEASUREMENTS)]
    for e, spec, variant in present:
        head = ([engine_link(e, base)] if not engine else []) + [spec + variant]
        values = [stats(cells.get((e, spec, variant, w), [])) for w in MEASUREMENTS]
        lines.append("| " + " | ".join(head + values) + " |")
    return lines if present else []


def group_table(gs, base):
    """One weights file, speculation and KV width: rows the measurements, columns NInferno and the
    engines compared with it."""
    engines = [OURS] + in_order({e for g in gs for e in g.others}, ENGINES)
    lines = ["| Measurement | " + " | ".join(engine_link(e, base) for e in engines) + " |",
             "|---|" + "---:|" * len(engines)]
    for g in sorted(gs, key=lambda g: (MEASUREMENTS.index(g.what), g.long_answers)):
        row = [fmt(g.rows[OURS]["value"])]
        for e in engines[1:]:
            x = g.ratio(e)
            row.append(f"{fmt(g.rows[e]['value'])} {times(x)}" if x is not None else "")
        lines.append(f"| {g.label()} | " + " | ".join(row) + " |")
    return lines


def tables(groups, base):
    """One table per weights file, speculation and KV width of the comparable groups."""
    lines = []
    by = defaultdict(list)
    for g in groups:
        if g.comparable:
            by[(g.weights, g.spec, g.draft, g.kv, g.batch, g.context != CONTEXT.get(g.concurrency))].append(g)
    for (_, spec, draft, kv, chunk, short), gs in sorted(by.items(), key=lambda x: (x[0][0], x[0][1] != "none",
                                                                             str(x[0][2]), -(x[0][3] or 0),
                                                                             -(x[0][4] or 0))):
        r = gs[0].rows[OURS]
        lines += [f"**{file_label(r)}** ([`{repo_of(r)}`](https://huggingface.co/{repo_of(r)})) · speculation "
                  f"{spec_text(spec, draft)} · KV {kv} bits"
                  + (f" · prefill batch {chunk}" if chunk != BATCH else "")
                  + (" · shorter context where the protocol's did not fit (chats only)" if short else ""),
                  "", *group_table(gs, base), ""]
    return lines


def not_comparable(groups, where):
    """Lines for the NInferno groups (or engines in them) left out, `where(group)` naming the place."""
    out = []
    for g in sorted(groups, key=lambda g: (g.gpu, g.model, g.weights, g.spec, MEASUREMENTS.index(g.what))):
        if OURS not in g.rows or len(g.rows) < 2:
            continue
        what = f"{where(g)}, {file_label(g.rows[OURS])}, speculation {spec_text(g.spec, g.draft)}, {g.label()}"
        if g.fault:
            out.append(f"- {what}: NInferno {g.fault}.")
        out += [f"- {what}: {ENGINES[e][0]} {why}." for e, why in sorted(g.excluded.items())]
    return ["## Not comparable", "", "Measured, but left out of the comparison:", "", *out, ""] if out else []


def sections(groups, base, by_gpu, gpus, models):
    """The detail of a GPU's or a model's page: one heading per model (or GPU), one table per weights
    file, speculation and KV width; then what was left out."""
    lines = []
    outer = (lambda g: g.model) if by_gpu else (lambda g: g.gpu)
    names = (lambda k: models[k]["name"]) if by_gpu else (lambda k: gpus[k]["name"])
    link = (lambda k: f"{base}models/{k}.md") if by_gpu else (lambda k: f"{base}gpus/{k}.md")
    for k in in_order({outer(g) for g in groups if g.comparable}, models if by_gpu else gpus):
        lines += [f"## [{names(k)}]({link(k)})", "", *tables([g for g in groups if outer(g) == k], base)]
    return lines + not_comparable(groups, lambda g: names(outer(g)))


def losses(groups, gpus, models, base):
    lost = sorted(((x, g, e) for g, e, x in ratios_of(groups) if x < 1), key=lambda t: t[0])
    if not lost:
        return []
    lines = ["| Ratio | Against | GPU | Model | Weights | Speculation | Measurement | NInferno | Other |",
             "|---:|---|---|---|---|---|---|---:|---:|"]
    for x, g, e in lost:
        lines.append(f"| {times(x)} | {engine_link(e, base)} | [{gpus[g.gpu]['name']}]({base}gpus/{g.gpu}.md) | "
                     f"[{models[g.model]['name']}]({base}models/{g.model}.md) | {file_label(g.rows[e])} | "
                     f"{spec_text(g.spec, g.draft)}{g.variant().replace(', long answers', '')} | {g.label()} | "
                     f"{fmt(g.rows[OURS]['value'])} | "
                     f"{fmt(g.rows[e]['value'])} |")
    return lines


def per_gpu_matrix(groups, gpus, base):
    """GPU rows x engine columns: the median ratio over every comparison on that GPU (count)."""
    cells = defaultdict(list)
    for g, e, x in ratios_of(groups):
        if g.default:
            cells[(g.gpu, e)].append(x)
    engines = in_order({e for _, e in cells}, ENGINES)
    lines = ["| GPU | " + " | ".join(engine_link(e, base) for e in engines) + " |", "|---|" + "---:|" * len(engines)]
    for gpu in in_order({k for k, _ in cells}, gpus):
        lines.append(f"| [{gpus[gpu]['name']}]({base}gpus/{gpu}.md) | " + " | ".join(
            f"{times(statistics.median(cells[(gpu, e)]))} ({len(cells[(gpu, e)])})" if (gpu, e) in cells else ""
            for e in engines) + " |")
    return lines


def preset_table(groups, base, preset):
    """One of NInferno's --activations modes over every other engine (the protocol's own setting): rows
    engine and speculation, columns the measurements."""
    cells = defaultdict(list)
    for g in groups:
        if g.comparable and g.default and preset in g.others:
            for e in g.others:
                if e not in PRESETS.values() and (x := g.ratio_over(preset, e)) is not None:
                    cells[(e, spec_text(g.spec, g.draft), g.long_answers, g.what)].append(x)
    present = sorted({k[:3] for k in cells}, key=lambda k: (list(ENGINES).index(k[0]), k[1] != "off", k[1], k[2]))
    if not present:
        return []
    lines = ["| Against | Speculation | " + " | ".join(HEAD[w] for w in MEASUREMENTS) + " |",
             "|---|---|" + "---:|" * len(MEASUREMENTS)]
    for e, spec, long in present:
        values = [stats(cells.get((e, spec, long, w), [])) for w in MEASUREMENTS]
        label = spec + (", long answers" if long else "")
        lines.append(f"| {engine_link(e, base)} | {label} | " + " | ".join(values) + " |")
    return lines


def page_index(groups, rows, gpus, models):
    n = len(ratios_of(groups))
    lines = ["# NInferno against other engines", "",
             "[All GPUs and models](../README.md) · strict comparisons on identical inputs, measured "
             f"{span(rows)}.", "", *rules("../"), "",
             f"{n} comparisons (one engine against NInferno in one measurement).", "",
             *([f"Out of the box, NInferno drafting (its default) against engines without speculation (theirs): "
                f"[every pair]({DRAFTING_PAGE}), the project README's first table.", ""]
               if drafting_pairs(groups) else []),
             "## Summary", "",
             "Each cell: the median ratio over all comparisons of that measurement, the lowest and highest, and how "
             "many NInferno wins of all.", "", *summary_table(groups, ""), "",
             "## By GPU", "",
             "Median ratio over every comparison on the GPU at the protocol's KV, batch and context, all "
             "measurements (number of comparisons).", "", *per_gpu_matrix(groups, gpus, ""), ""]
    for preset, title, text in (
            (EXACT, "NInferno's exact preset",
             "`--activations exact` with a BF16 KV cache (the UI's *exact* precision): every quantized linear keeps "
             "16-bit activations, so an answer does not depend on the load. These rows are of builds that kept "
             "them in BF16 everywhere, before [the ring kernel](../../cli.md#activation-precision)."),
            ("ninferno-int8", "NInferno's int8 activations",
             "`--activations int8` (Qwen families): int8 activations also on the sites the artifact kept BF16. On "
             "GGUF K-quants the default (`fast`) already takes int8 activations on its wide calls, so the two "
             "mostly run at one speed there (the ×1.00 of the summary); they part on checkpoints whose "
             "artifact kept BF16 or 4-bit activations (AWQ, NVFP4).")):
        table = preset_table(groups, "", preset)
        if table:
            lines += [f"## {title}", "", text + f" Its tokens per second over each other engine's; the "
                      f"*{ENGINES[preset][0]}* rows of the summary above give the default's speed over it.", "",
                      *table, ""]
    lost = losses(groups, gpus, models, "")
    if lost:
        lines += ["## Where NInferno is slower", "", *lost, ""]
    lines += ["## Engines", "", *version_lines(rows), ""]
    return "\n".join(lines)


INTRO = ("Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, "
         "**bold** slower). Inputs identical within a table ([rules](../README.md)).")


def page_gpu(gpu, groups, rows, gpus, models, own_page):
    info = gpus[gpu]
    mine = [g for g in groups if g.gpu == gpu]
    own = f" · [NInferno on this GPU](../../gpus/{gpu}.md)" if own_page else ""
    lines = [f"# {info['name']}: NInferno against other engines", "",
             f"{info['chip']}, sm_{info['sm']}, {info['vram_gb']} GB · [all comparisons](../README.md){own}", "",
             INTRO, "", *summary_table(mine, "../"), "", *sections(mine, "../", True, gpus, models),
             f"<sub>Measured {span([r for r in rows if r['_gpu'] == gpu])} · "
             "[methodology](../../methodology.md)</sub>", ""]
    return "\n".join(lines)


def page_model(model, groups, rows, gpus, models, own_page):
    info = models[model]
    mine = [g for g in groups if g.model == model]
    own = f" · [NInferno with this model](../../models/{model}.md)" if own_page else ""
    lines = [f"# {info['name']}: NInferno against other engines", "",
             f"[`{info['hf']}`](https://huggingface.co/{info['hf']}) · [all comparisons](../README.md){own}", "",
             INTRO, "", *summary_table(mine, "../"), "", *sections(mine, "../", False, gpus, models)]
    width = width_groups([r for r in rows if r["_model"] == model])
    if width:
        lines += ["## Same weight width, different formats", "",
                  "A looser comparison: NInferno on one weights file against engines on another file of the same "
                  "model and nominal width (a GGUF Q4 against AWQ 4-bit or NVFP4), everything else as above. The "
                  "formats differ in what they keep, so these numbers also measure the format.", "",
                  "| GPU | Width | Speculation | Measurement | Engine and weights: tok/s |", "|---|---:|---|---|---|"]
        for key, cells in sorted(width, key=lambda kc: (list(gpus).index(kc[0][0]), kc[0][2], kc[0][3],
                                                         MEASUREMENTS.index(kc[0][6]), str(kc[0][7]))):
            gpu, _, bits, spec, draft, _, what, pset, _, _ = key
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
    vs = versions([r for r in rows if r["engine"] == engine])[engine]
    lines = [f"# NInferno against {name}", "",
             f"[{name}]({url}) {', '.join(f'`{v}`' for v in vs)} · [all comparisons](../README.md)", "",
             "Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is "
             "faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).", "",
             *summary_table(groups, "../", engine=engine), "",
             "| GPU | Model | Weights | Speculation | KV | " + " | ".join(HEAD[w] for w in MEASUREMENTS) + " |",
             "|---|---|---|---|---:|" + "---:|" * len(MEASUREMENTS)]
    cells = defaultdict(dict)
    for g, e, x in ratios_of(groups):
        if e == engine:
            cells[(g.gpu, g.model, g.weights, g.spec, g.draft, g.kv, g.long_answers, g.batch)][g.what] = (x, g)
    for key in sorted(cells, key=lambda k: (list(gpus).index(k[0]), list(models).index(k[1]), k[2], k[3] != "none",
                                            k[6], -(k[5] or 0), -(k[7] or 0))):
        gpu, model, _, spec, draft, kv, long, chunk = key
        d = cells[key]
        g = next(iter(d.values()))[1]
        lines.append(f"| [{gpus[gpu]['name']}](../gpus/{gpu}.md) | [{models[model]['name']}](../models/{model}.md) | "
                     f"{file_label(g.rows[OURS])} | "
                     f"{spec_text(spec, draft)}{g.variant().replace(f', KV {kv} bits', '')} | "
                     f"{kv} | "
                     + " | ".join(times(d[w][0]) if w in d else "" for w in MEASUREMENTS) + " |")
    flags = sorted({r["flags"] for r in rows if r["engine"] == engine})
    lines += ["", f"<sub>Measured {span([r for r in rows if r['engine'] == engine])} · "
              "[methodology](../../methodology.md)</sub>", "",
              "<details><summary>Server flags of every row</summary>", "", "```", *flags, "```", "", "</details>", ""]
    return "\n".join(lines)


def pair_section(gpu, model, groups, base):
    """For a GPU x model run page: this pair's strict comparisons, or nothing."""
    mine = [g for g in groups if g.gpu == gpu and g.model == model]
    if not any(g.comparable for g in mine):
        return []
    return ["## Against other engines", "",
            f"Tokens per second on identical inputs ([rules]({base}compare/README.md)); beside each other engine, "
            "NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).", "",
            *tables(mine, f"{base}compare/"),
            f"All engines on this GPU: [comparisons]({base}compare/gpus/{gpu}.md)."]


# The README's columns: the decisive first (one stream, eight streams), then the 24K prompt's prefill
README_COLUMNS = (("One stream", "c1"), ("8 streams", "c8"), ("Prefill 24K", "prefill"))


def readme_cells(found, e):
    """[[ratio]] of engine `e` in `found` [(group, engine, ratio)] per README column. Chats come from the
    protocol's short-answer prompts, or for an engine with none (Ollama) from the long-answer prompts it
    is compared on."""
    mine = [(g, x) for g, f, x in found if f == e]
    standard = any(g.what.startswith("c") and not g.long_answers for g, _ in mine)
    return [[x for g, x in mine if g.what == w and (w == "prefill" or g.long_answers != standard)]
            for _, w in README_COLUMNS]


MIN_PAIRS = 3  # a README cell's median needs this many pairs; fewer show "–" and are named under the table


def wins(ratios):
    """"×2.20 · 85/86": the median ratio and the pairs NInferno wins of all; "–" below MIN_PAIRS."""
    if len(ratios) < MIN_PAIRS:
        return "–"
    return f"{times(statistics.median(ratios))} · {sum(1 for x in ratios if x > 1)}/{len(ratios)}"


def engine_table(found):
    """README table lines, one row per other engine in `found` [(group, engine, ratio)], and a line naming
    the cells with too few pairs for a median (none: no line)."""
    rows, thin = [], []
    for e in in_order({e for _, e, _ in found} - set(PRESETS.values()), ENGINES):
        cells = readme_cells(found, e)
        if any(cells):
            rows.append(f"| {ENGINES[e][0]} | " + " | ".join(wins(v) for v in cells) + " |")
            thin += [f"{ENGINES[e][0]} {h.lower()} {len(v)}" for (h, _), v in zip(README_COLUMNS, cells)
                     if len(v) < MIN_PAIRS]
    if not rows:
        return []
    note = ([f"–: fewer than {MIN_PAIRS} pairs measured so far ({', '.join(thin)})."] if thin else [])
    return ["| Engine | " + " | ".join(h for h, _ in README_COLUMNS) + " |",
            "|---|" + "---:|" * len(README_COLUMNS), *rows] + (["", *note] if note else [])


DRAFTING_RULE = ("A pair counts only when both engines ran one GPU, one weights file (the same sha256, or the same "
                 "pinned repository revision for vLLM and SGLang), the same "
                 "prompts, 16-bit KV cache, 2048-token prefill batch and context, every answer 512 tokens; "
                 "NInferno drafting with MTP ×3 (DFlash ×7 where NInferno has no MTP ×3 row). Its default "
                 "`--spec auto` picks the drafter and depth per card and load; at 4 to 8 streams it runs about 8–12 % "
                 "below MTP ×3 on RTX 30 cards and about 3 % below on an RTX 4090 (#1412, one model). The other "
                 "engine without speculation (ninfer-all, "
                 "whose docs start it drafting, with the same method and depth).")


def readme_line(groups, base):
    """The project README's summary. First out of the box: NInferno as it serves by default, drafting,
    over each other engine as it starts by default, without speculation (drafting_pairs). Then like for
    like, no speculation on either side. Cells: the median of NInferno's ratio and the pairs it wins, at
    one stream, eight streams and the 24K prefill. Last, one line on what NInferno's own exact mode costs
    against its default; the modes (PRESETS) are NInferno itself, so they are not rows of the tables."""
    pairs = drafting_pairs(groups)
    n_models = len({g.model for g, _, _, _ in pairs})
    drafted = engine_table([(plain, e, x) for _, plain, e, x in pairs])
    found = [(g, e, x) for g, e, x in ratios_of(groups) if g.spec == "none" and g.default]
    strict = engine_table(found)
    if not drafted and not strict:
        return []
    lines = []
    if drafted:
        lines += ["**Out of the box**, NInferno decodes speculatively: a light drafter proposes tokens and the "
                  "full model checks every one, so the output follows the full model's distribution. llama.cpp, "
                  "ik_llama.cpp, Ollama, vLLM and SGLang do not draft unless set up to. NInferno drafting at a "
                  "fixed MTP ×3 (DFlash ×7) over each engine as it starts by default, on the same weights, GPU and "
                  f"prompts, on the {n_models} models with a drafter measured: the median, and the pairs NInferno "
                  "wins of all (above ×1.00 NInferno is faster, **bold** slower).", "",
                  *drafted, "", DRAFTING_RULE, ""]
    if strict:
        lines += ["**Like for like**, no speculation on either side, the same weights, KV width and batch:", "",
                  *strict, ""]
    exact = PRESETS.get("exact")
    if exact in {e for _, e, _ in found}:
        m = [statistics.median(v) if v else None for v in readme_cells(found, exact)]
        if m[0] is not None and m[2] is not None:
            lines += [f"Exact mode (`--activations exact`), the same tokens whatever the load: the default runs "
                      f"prefill ×{m[2]:.2f} and one stream ×{m[0]:.2f} as fast as it.", ""]
    links = ([f"[Every out-of-the-box pair]({base}compare/{DRAFTING_PAGE})"] if drafted else []) + [
        f"[all comparisons, MTP against MTP too]({base}compare/README.md)"]
    return lines + [" · ".join(links) + "."]


DRAFTING_PAGE = "out-of-the-box.md"


def page_drafting(groups, gpus, models):
    """compare/out-of-the-box.md: every out-of-the-box pair of the README's first table, with both speeds."""
    pairs = drafting_pairs(groups)
    found = [(plain, e, x) for _, plain, e, x in pairs]
    lines = ["# Out of the box: NInferno drafting against other engines without speculation", "",
             "[All comparisons](README.md) · the project README's first table. NInferno serves with speculative "
             "decoding by default (`--spec auto`); llama.cpp, ik_llama.cpp, Ollama, vLLM and SGLang do not draft "
             "unless set up to, while ninfer-all's and NInfer's docs start their servers drafting. Each pair below "
             "puts NInferno's drafting row beside another engine's row as that engine starts by default: without "
             "speculation, or (ninfer-all, NInfer) drafting with the same method and depth; everything else is "
             "the same.", "",
             f"- {DRAFTING_RULE}",
             "- NInferno's row is chosen by method, never by speed: MTP ×3 where measured, else DFlash ×7, else "
             "DFlash2 ×7. Its default `--spec auto` drafts with the method and depth tuned per GPU; these rows "
             "keep the comparison's fixed depth.",
             "- The other engine's prompt token counts are NInferno's and every answer it wrote is 512 tokens "
             "long, as NInferno's.",
             "- Ratio = NInferno's tokens per second over the other engine's: above 1 NInferno is faster; "
             "**bold**, slower. Prefill includes NInferno's drafter.",
             "- Other rules: [all comparisons](README.md).", "",
             f"{len(pairs)} pairs.", "",
             "## Summary", "",
             "Each cell: the median ratio over all pairs of that measurement, the lowest and highest, and how many "
             "NInferno wins of all.", "",
             "| Against | " + " | ".join(HEAD[w] for w in MEASUREMENTS) + " |",
             "|---|" + "---:|" * len(MEASUREMENTS)]
    for e in in_order({e for _, e, _ in found}, ENGINES):
        for long in (False, True):
            cells = [[x for g, f, x in found if f == e and g.what == w and g.long_answers == long]
                     for w in MEASUREMENTS]
            if any(cells):
                lines.append(f"| {engine_link(e, '')}{', long answers' if long else ''} | "
                             + " | ".join(stats(v) for v in cells) + " |")
    lines += ["", "## Every pair", "",
              "| GPU | Model | Weights | Measurement | NInferno speculation | NInferno | Against | Its speculation "
              "| Other | Ratio |",
              "|---|---|---|---|---|---:|---|---|---:|---:|"]
    for d, plain, e, x in sorted(pairs, key=lambda p: (list(gpus).index(p[1].gpu), list(models).index(p[1].model),
                                                       p[1].weights, MEASUREMENTS.index(p[1].what),
                                                       p[1].long_answers, list(ENGINES).index(p[2]))):
        lines.append(f"| [{gpus[plain.gpu]['name']}](gpus/{plain.gpu}.md) | "
                     f"[{models[plain.model]['name']}](models/{plain.model}.md) | {file_label(plain.rows[e])} | "
                     f"{plain.label()} | {spec_text(d.spec, d.draft)} | {fmt(d.rows[OURS]['value'])} | "
                     f"{engine_link(e, '')} | {spec_text(plain.spec, plain.draft)} | {fmt(plain.rows[e]['value'])} | "
                     f"{times(x)} |")
    return "\n".join(lines + [""])


def pages(out, rows, gpus, models, own_gpus, own_models):
    """({path: text} of every comparison page, the groups); own_gpus, own_models: the slugs that have
    NInferno's own pages (docs/performance/gpus, models), which the comparison pages link."""
    groups = strict_groups(rows)
    found = ratios_of(groups)
    result = {out / "compare" / "README.md": page_index(groups, rows, gpus, models)}
    if drafting_pairs(groups):
        result[out / "compare" / DRAFTING_PAGE] = page_drafting(groups, gpus, models)
    for gpu in {g.gpu for g, _, _ in found}:
        result[out / "compare" / "gpus" / f"{gpu}.md"] = page_gpu(gpu, groups, rows, gpus, models, gpu in own_gpus)
    for model in {g.model for g, _, _ in found}:
        result[out / "compare" / "models" / f"{model}.md"] = page_model(model, groups, rows, gpus, models,
                                                                        model in own_models)
    for e in {e for _, e, _ in found}:
        result[out / "compare" / "engines" / f"{e}.md"] = page_engine(e, groups, rows, gpus, models)
    return result, groups
