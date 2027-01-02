"""Maintainer tool: put a spec-tune result into the drafter registry.

    python tools/spec/registry_add.py MODEL_ID PUBLISHED.json [--registry PATH] [--requires a,b]
                                      [--fallback]
    python tools/spec/registry_add.py MODEL_ID LOAD.json --load [--registry PATH] [--requires a,b]
                                      [--fallback] [--create | --create-from CLASS|pair:GPU]

PUBLISHED.json is what `ninferno-gemma4 <artifact> spec-tune --publish FILE` or
`ninferno spec-tune <artifact> --publish FILE` wrote: one profile for one GPU class (the chip, e.g.
gb202, unless spec-tune was given --gpu-class). It replaces the model entry's profile with the
same gpu_class, applies_to and requires (or is appended), so re-running a tune on the same
hardware updates the entry in place. --requires names the drafters the profile needs (a Qwen entry
has one profile with the DFlash2 companion and one without). A profile whose choices run a
drafter variant ("assistant.q8": NInferno's own quantization the converter builds beside a drafter
that declares "variants") requires it, whether or not --requires says so, so that a model without
the variant attached takes the class's profile of the published drafters.

--fallback also writes the "*" profile (GPUs nobody measured) with the same requires from it: its
"portable" choices when spec-tune wrote them (per family and default, the shallowest
configuration within 2% of the best here, over what a serving Engine runs; src/spec/profile.h),
else the same configurations; each with the watchdog floor measured here (tokens per round at
which a round costs what plain decode of its tokens does: a ratio, so the best guess for another
GPU, and without it an unmeasured GPU runs with no working watchdog) and the speeds measured here,
of which a start reads the gain: without one it drafts for a single chat alone (#2712).
Without portable choices, a profile's "served" choices (what a serving Engine runs,
src/spec/engine_support.h) are carried the same way; its "fit_fallback" (src/spec/profile.h) is
carried either way. A tune published before spec-tune wrote portable choices is brought up to date
from its saved profile (spec-tune --out) without measuring again: `ninferno spec-reselect SAVED.json
--publish PUBLISHED.json --gpu-class ... --gpu ... --applies-to ... --measured-on ...` (with
`--engine gemma4_text` for a Gemma 4 tune), then this tool with --fallback.

--load merges instead what `ninferno spec-tune <artifact> --load C,... --publish FILE` wrote: the
bounds under decode load (src/spec/profile.h, "load") measured for one GPU class. They go into
every profile of the entry with that gpu_class and requires (and applies_to, when the file names
repositories) measured on the table's quantization (--quant, else its load_measured_on's; a class
with no profile of it: those that name none), replacing an earlier table; --fallback also puts them into the "*" profile with the
same requires. A table spec-tune marked "load_partial" (a concurrency it could not decide) is
merged with a warning, and the profiles keep the mark (so does a re-tune, and the "*" profile
--fallback derives). Before merging a table for a class that borrows one today, A/B the server's
defaults on a short chat against the release: spec-tune --load needs a 3 % gain over plain on
sampled thinking prompts, yet a short greedy chat can still gain where it picks plain (gpt-oss-20b,
RTX 3090: a ga102 table going plain from 3 lanes lost 8 % at C=4 to the borrowed ga100 table).
--create makes the profile when the class has none: the "*" profile's
choices (what serve --spec auto ran there, so what the bounds were measured with) for the file's
applies_to. --create-from TEMPLATE (implies --create) takes them from another template: a GPU
class (its profile with the same requires: Nemotron 3.5, which has no "*" profile, ran the ga102
profile on Volta), or "pair:GPU" with --target REPO@COMMIT --quant LABEL, the registry pair of that
target measured on GPU (the tune key's class, "gv100:80sm"), where a pair serves the class and no
published profile drafts as it does. Either way the choices keep only their configuration, drafter
and floor (no speeds measured on another card), and the profile names the copied floors'
"floors_from", which the engine counts in no floor ceiling or median: the record they came from is
counted where it was measured (a pair never), so a made profile moves no other GPU's watchdog.

A profile names the repository and quantization it was measured on ("measured_repo", "quant":
src/spec/profile.h; a start serving that very quantization of that repository takes it first within
its class, #1508): --quant LABEL, else the label and the "org/name" its measured_on names ("unsloth/
X-GGUF --quant UD-Q4_K_XL --with-drafters artifact, ...", "X-UD-Q4_K_XL-dflash2.ninferno"; nothing for
a profile made from another's choices). Profiles of one class, applies_to and requires but of two
measurements are both kept; one that names none is replaced by a re-tune. --backfill-quant names
them in every profile that does not yet:

    python tools/spec/registry_add.py --backfill-quant [--registry PATH]

Every write stamps the registry (write_registry): a profile that is new or changed gets
"measured_at" (today, UTC), every profile its "revision" (a hash of its content), and the registry,
when anything changed, the next "version" and today's "published". The version orders registries
(a newer one downloaded later can override the compiled-in one, as --drafter-registry FILE does
from a file today); a revision names the table a server runs. After a hand edit,

    python tools/spec/registry_add.py --restamp [--registry PATH]

stamps the registry the same way.

--pair puts a lab measurement of one target with its drafters into the registry's "pairs"
(src/spec/pairs.h: a start resolves a pair by the target's weights before any published profile):

    python tools/spec/registry_add.py --pair TUNE.json --manifest MANIFEST.json
                                      --target REPO@COMMIT --quant LABEL --weights SHA256[,...]

TUNE.json is what `ninferno spec-tune <artifact> --out FILE` saved (its measurements), MANIFEST.json
the drafter manifest beside the artifact (<artifact>.speculation.json: the engine family and the
drafters attached, each separate one by repo@revision, recorded as what was measured), --weights the
SHA-256 of the target's weight files as the hub lists them (the pair's key; order does not matter),
--quant the quantization label ("Q4_K_M"; "" for a checkpoint's own weights: its bit class). The
card's generation comes from the tune's GPU class through the PCI facts table
(src/core/data/gpu_facts.json: "ad104" is sm89). A pair of the same target, generation and GPU class
is replaced. A tune of this speculation engine (src/spec/profile.h kSpecEngineVersion) also takes out
every record of its model, by the repository's name (repo_model), that another version measured: a
start reads none of them (src/spec/pairs.h).

--from-user-run takes a user's spec-tune from the measurement kit (tools/kit/measure.py --spec-tune;
docs/maintainer/user-measurement-kit.md) as a candidate:

    python tools/spec/registry_add.py --from-user-run RUN.json --accept-user [--run ID]

It validates the file again (tools/kit/validate.py) and refuses unless the spec run is a registry
candidate, and without --accept-user. The pair is built as --pair builds it, from the tune, the
manifest and the target's revision and weights the run recorded, marked "user_kit" and with the
user's board ("board", the PCI device id) instead of a lab board. It goes into --user-pairs FILE
(tools/spec/user_pairs.json), not the registry: the engine embeds the registry (its hash is in every
manifest), and a user's entry is recorded for a maintainer's PR, never served, and never in place of
a lab pair (a lab pair of the target on the same chip in --registry refuses it).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import functools
import hashlib
import json
import math
import re
import sys
from pathlib import Path

CHOICE_KEYS = ("config", "drafter", "floor_tokens_per_round")
# What a choice gained where it was measured. The "*" fallback carries them too: a start scales that
# gain by its own card's price of the joint verify, and drafts for one chat alone without it (#2712).
GAIN_KEYS = ("acceptance", "plain_tok_s", "speedup", "tok_s", "tokens_per_round")


def revision_of(profile: dict) -> str:
    """12 hex digits of the SHA-256 of the profile's canonical JSON, its own "revision" left out."""
    body = {k: v for k, v in profile.items() if k != "revision"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def stamped(profile: dict, measured_at: str) -> dict:
    """`profile` with "measured_at" after "measured_on" (else last) and "revision" last."""
    out = {}
    for k, v in profile.items():
        if k in ("measured_at", "revision"):
            continue
        out[k] = v
        if k == "measured_on":
            out["measured_at"] = measured_at
    out.setdefault("measured_at", measured_at)
    out["revision"] = revision_of(out)
    return out


def stamp_registry(registry: dict, before: dict | None, today: str) -> bool:
    """Stamps `registry` against `before` (its content when read; None: nothing to compare, so only
    missing stamps are added). Returns whether anything changed."""
    # What was measured: naming its quantization ("quant", --backfill-quant) measures nothing again.
    measured = lambda p: revision_of({k: v for k, v in p.items() if k not in ("measured_at", "quant", "measured_repo")})
    old = {}
    for m in (before or {}).get("models", []):
        for p in m.get("profiles", []):
            old.setdefault(m.get("id"), set()).add(measured(p))
    for m in registry.get("models", []):
        profiles = []
        for p in m.get("profiles", []):
            unchanged = measured(p) in old.get(m.get("id"), set())
            date = p.get("measured_at") if (unchanged or before is None) and p.get("measured_at") else today
            profiles.append(stamped(p, date))
        m["profiles"] = profiles
    strip = lambda r: {k: v for k, v in r.items() if k not in ("version", "published")}
    changed = before is not None and strip(registry) != strip(before)
    if changed:
        registry["version"] = int(before.get("version", 0)) + 1
        registry["published"] = today
    return changed


def write_registry(registry: dict, before: dict | None, path: Path) -> None:
    """Stamps `registry` (stamp_registry) and writes it to `path` (LF, two-space indent)."""
    stamp_registry(registry, before, datetime.datetime.now(datetime.timezone.utc).date().isoformat())
    with open(path, "w", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(registry, indent=2, ensure_ascii=False) + "\n")


def fallback_of(profile: dict) -> dict:
    """The "*" profile carrying `profile`'s portable choices (else its choices), floors and gains."""
    strip = lambda c: {k: c[k] for k in CHOICE_KEYS + GAIN_KEYS if k in c}
    portable = profile.get("portable")
    which = "the shallowest choices within 2% of the best" if portable else "the choices"
    out = {
        "gpu_class": "*",
        "applies_to": [],
        "measured_on": f"fallback for unmeasured GPUs: {which} measured on {profile.get('gpu', '?')} "
                       f"({profile.get('gpu_class')}), {profile.get('measured_on', '')}",
        "source": profile.get("source", ""),
    }
    if profile.get("requires"):
        out["requires"] = profile["requires"]
    choices = portable or profile
    for key in ("default", "non_thinking", "thinking"):
        if key in choices:
            out[key] = strip(choices[key])
    # The portable choices are over what a serving Engine runs: no "served" beside them.
    if "served" in profile and not portable:  # what a serving Engine runs, when the choices need more
        served = profile["served"]
        out["served"] = {key: strip(served[key]) for key in ("default", "non_thinking", "thinking") if key in served}
    if "fit_fallback" in profile:  # what runs when the chosen drafter does not fit the context
        out["fit_fallback"] = strip(profile["fit_fallback"])
    if "load" in profile:  # the bounds under decode load
        out["load"] = profile["load"]
        # Worded as merge_load words the table --load --fallback puts into the "*" profile.
        out["load_measured_on"] = (f"fallback for unmeasured GPUs: {profile.get('gpu', '?')} "
                                   f"({profile.get('gpu_class')}), {profile.get('load_measured_on', '')}")
        if profile.get("load_partial"):
            out["load_partial"] = True
    return out


def created_profile(model: str, profiles: list[dict], pairs: list[dict], template: str, target: str,
                    load: dict) -> dict:
    """The profile --create (template "*") or --create-from TEMPLATE makes for `load`'s class: the
    template's choices (what served there, so what the bounds were measured with), each stripped to
    its configuration, drafter and floor (no speeds measured on another card), its "served" and
    "fit_fallback" alike. TEMPLATE is a GPU class (its profile of the same requires, one for any
    repository first) or "pair:GPU", the registry pair `target` ("org/name@commit QUANT") measured on
    GPU (its tune's key). The floors are the template's copies: "floors_from" names it, and the
    engine counts them in no ceiling or median (src/spec/manifest.cpp collect_floors)."""
    strip = lambda c: {k: c[k] for k in CHOICE_KEYS if k in c}
    requires = sorted(load.get("requires") or [])
    if template.startswith("pair:"):
        gpu = template[len("pair:"):]
        found = [p for p in pairs if p.get("target_repo") == target and
                 p.get("tune", {}).get("key", {}).get("gpu") == gpu]
        if len(found) != 1:
            raise SystemExit(f"{model}: {len(found)} registry pairs of {target!r} on {gpu}")
        source = found[0]["tune"]
        whose = f"the registry pair {target} on {gpu}"
        origin = f"spec-tune {source.get('created', '')}, {source.get('settings', '')}"
        made_from = whose
    else:
        same = [p for p in profiles if p.get("gpu_class") == template and
                sorted(p.get("requires") or []) == requires]
        source = next((p for p in same if not p.get("applies_to")), same[0] if same else None)
        if source is None:
            raise SystemExit(f"{model}: no {template} profile with requires {requires}")
        whose = ("the * fallback" if template == "*" else
                 f"the {template} profile ({source.get('gpu', '?')})")
        origin = source.get("measured_on", "")
        made_from = source.get("source", "")
    made = {"gpu_class": load["gpu_class"], "gpu": load.get("gpu", ""),
            "applies_to": load.get("applies_to") or [],
            "measured_on": f"choices: {whose}'s, without its speeds ({origin}); load measured here",
            "source": made_from,
            "floors_from": whose}
    if requires:
        made["requires"] = requires
    for key in ("default", "non_thinking", "thinking"):
        if key in source:
            made[key] = strip(source[key])
    if source.get("served"):
        made["served"] = {k: strip(v) for k, v in source["served"].items()
                          if k in ("default", "non_thinking", "thinking")}
    if source.get("fit_fallback"):
        made["fit_fallback"] = strip(source["fit_fallback"])
    return made


LOAD_KEYS = ("load", "load_measured_on", "load_partial")


def kind(p: dict) -> str:
    """The drafter kind of a profile's default ("mtp:5+head" -> "mtp"): a load table measured with
    one kind says nothing of another's rounds."""
    return p.get("default", {}).get("config", "").split(":")[0]


def check_load(table: list[dict]) -> None:
    """Refuses a table the Engine refuses (src/spec/profile.cpp parse_load): lanes ascending from 2,
    depths 0..15, no speculating bound after a bound of 0, a draft_width (block or drafts) only on a
    speculating bound."""
    lanes, plain = 1, False
    for bound in table:
        width = bound.get("draft_width")
        if (bound["lanes"] <= lanes or not 0 <= bound["depth"] <= 15 or (plain and bound["depth"] != 0)
                or (width is not None and (width not in ("block", "drafts") or bound["depth"] == 0))):
            raise SystemExit(f"load table {table} is invalid: lanes ascending from 2, depths 0..15, "
                             "no nonzero depth after a 0, draft_width block or drafts on a nonzero "
                             "depth only")
        lanes, plain = bound["lanes"], bound["depth"] == 0


def merge_load(profiles: list[dict], load: dict, fallback: bool, quant: str = "",
               repo: str = "") -> int:
    """Puts `load`'s bounds into the matching profiles; returns how many it changed. Of the class's
    profiles, those measured on `quant` (the quantization the table was measured on), else those
    that name no quantization (published before it was recorded): a table measured on one
    quantization never lands on another's profile. A profile that names another measured
    repository than `repo` (when given) never takes it either."""
    check_load(load["load"])
    requires = sorted(load.get("requires") or [])
    applies = sorted(load.get("applies_to") or [])
    measured = lambda p: (p.get("quant") or "").lower()
    bare = lambda r: r.split("@")[0].lower()
    of_class = [p for p in profiles if p.get("gpu_class") == load["gpu_class"] and
                sorted(p.get("requires") or []) == requires and
                (not applies or sorted(p.get("applies_to") or []) == applies) and
                (not repo or not p.get("measured_repo") or bare(p["measured_repo"]) == bare(repo))]
    scope = quant.lower() if quant and any(measured(p) == quant.lower() for p in of_class) else ""
    changed = 0
    for p in profiles:
        cls = p.get("gpu_class")
        if sorted(p.get("requires") or []) != requires:
            continue
        if any(p is q for q in of_class) and measured(p) == scope:
            p["load"] = load["load"]
            p["load_measured_on"] = load.get("load_measured_on", "")
        elif fallback and cls == "*":
            p["load"] = load["load"]
            p["load_measured_on"] = (f"fallback for unmeasured GPUs: {load.get('gpu', '?')} "
                                     f"({load['gpu_class']}), {load.get('load_measured_on', '')}")
        else:
            continue
        # A table with concurrencies spec-tune could not decide says so, until a full tune
        # replaces it.
        if load.get("load_partial"):
            p["load_partial"] = True
        else:
            p.pop("load_partial", None)
        changed += 1
    return changed


# A hub repository and the quantization label beside it ("unsloth/X-GGUF --quant UD-Q4_K_XL",
# "unsloth/X-GGUF UD-Q4_K_XL"), and a quantization label alone (a file name's "X-UD-Q4_K_XL-dflash2",
# "X UD-IQ3_XXS GGUF"; never a KV codec such as "BF16 KV").
QUANT = r"(?:UD-)?I?Q[1-8](?:_[A-Z0-9]+)+"
REPO_QUANT = re.compile(r"(?<![\w./-])([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)\s+(?:--quant\s+)?(" + QUANT +
                        r"|BF16|F16|MXFP4(?:_MOE)?)(?![\w.])")
QUANT_LABEL = re.compile(r"(?<![\w.])(" + QUANT + r")(?!\w|\.\d)")


def measured_of(profile: dict) -> tuple[str, str]:
    """The repository and the quantization `profile` was measured on ("measured_repo", "quant"),
    else what its measured_on names ("" for either it does not). Nothing for the "*" fallback nor
    for a profile made from another's choices (created_profile: "choices: ..."), whose speeds were
    not measured on it."""
    on = profile.get("measured_on", "")
    if profile.get("gpu_class") == "*" or on.startswith(("choices:", "fallback")):
        return profile.get("measured_repo", ""), profile.get("quant", "")
    pair = REPO_QUANT.search(on)
    repo = profile.get("measured_repo") or (pair.group(1) if pair else "")
    quant = profile.get("quant") or (pair.group(2) if pair else next(iter(QUANT_LABEL.findall(on)), ""))
    return repo, quant


def quant_of(profile: dict) -> str:
    """The quantization `profile` was measured on (measured_of)."""
    return measured_of(profile)[1]


def with_measured(profile: dict, repo: str, quant: str) -> dict:
    """`profile` naming the repository and quantization it was measured on ("measured_repo" and
    "quant" after "applies_to", else last); a field with nothing to name is left out."""
    named = {k: v for k, v in (("measured_repo", repo), ("quant", quant)) if v}
    if all(profile.get(k) == v for k, v in named.items()):
        return profile
    out = {}
    for k, v in profile.items():
        if k in named:
            continue
        out[k] = v
        if k == "applies_to":
            out.update(named)
    for k, v in named.items():
        out.setdefault(k, v)
    return out


def same_measurement(old: dict, new: dict) -> bool:
    """Whether a profile `new` of the same class, applies_to and requires replaces `old`: measured
    on the same repository and quantization, or `old` names none (a profile published before they
    were recorded)."""
    return all(not old.get(k) or old.get(k) == new.get(k) for k in ("measured_repo", "quant"))


def put(profiles: list[dict], profile: dict) -> list[dict]:
    ident = lambda p: (p.get("gpu_class"), sorted(p.get("applies_to") or []), sorted(p.get("requires") or []))
    same = lambda p: ident(p) == ident(profile) and same_measurement(p, profile)
    # A profile it replaces keeps its place (a re-tune changes one entry, not the order).
    at = next((i for i, p in enumerate(profiles) if same(p)), None)
    profiles = [p for p in profiles if not same(p)]
    if at is None:
        # Measured classes before the "*" fallback, so an exact class is found first when read in order.
        at = len(profiles) if profile.get("gpu_class") == "*" else sum(1 for p in profiles if p.get("gpu_class") != "*")
    profiles.insert(at, profile)
    return profiles


FACTS = Path(__file__).resolve().parents[2] / "src/core/data/gpu_facts.json"


def label_bits(label: str) -> float:
    """A quantization label's bits per weight as spec::label_bits reads it (src/spec/pairs.cpp)."""
    text = label.lower()
    if not text or "bf16" in text or "f16" in text:
        return 16
    if "f32" in text:
        return 32
    if "fp4" in text:
        return 4
    match = re.search(r"(?:^|[-_])[it]?q([0-9])", text)
    return float(match.group(1)) if match else 16


def generation_of(gpu_class: str) -> str:
    """The architecture generation of a GPU class ("ad104:60sm" -> "sm89"), from the facts table."""
    chip = gpu_class.split(":")[0].lower()
    for row in json.loads(FACTS.read_text(encoding="utf-8"))["gpus"]:
        if row.get("chip", "").lower() == chip and row.get("cc"):
            return f"sm{row['cc']}"
    raise SystemExit(f"no generation for GPU class {gpu_class!r} in {FACTS.name}")


# The lab's boards by GPU class (the tunes' key.gpu): their PCI product ids in
# src/core/data/gpu_facts.json, as nvidia-smi reads them on the stands (pci.device_id, 2026-10-29).
# A chip has several ids (a 3060 Lite Hash Rate, a 2080 Ti Rev. A beside the non-A); the
# stand's own is the one listed. Their rates are the same rows of the facts table either way.
LAB_BOARDS = {
    "ad104:60sm": "0x2782",   # GeForce RTX 4070 Ti
    "ad103:66sm": "0x2705",   # GeForce RTX 4070 Ti SUPER
    "ad102:128sm": "0x2684",  # GeForce RTX 4090
    "ad106:34sm": "0x2805",   # GeForce RTX 4060 Ti 16GB
    "gb203:70sm": "0x2C05",   # GeForce RTX 5070 Ti
    "gb202:170sm": "0x2B85",  # GeForce RTX 5090
    "ga106:28sm": "0x2504",   # GeForce RTX 3060 Lite Hash Rate
    "ga102:82sm": "0x2204",   # GeForce RTX 3090
    "tu102:68sm": "0x1E07",   # GeForce RTX 2080 Ti Rev. A
    "tu104:40sm": "0x1E84",   # GeForce RTX 2070 SUPER (rented, Vast: #1331)
    "gv100:80sm": "0x1DBA",   # Quadro GV100
}


def chip_of_board(board) -> str:
    """The chip of a PCI product id ("0x1E07" or 0x1E07) in the facts table; "" when unknown."""
    if board in (None, "", 0):
        return ""
    try:
        wanted = int(board, 16) if isinstance(board, str) else int(board)
    except ValueError:
        return ""
    return _board_chips().get(wanted, "")


@functools.lru_cache(maxsize=1)
def _board_chips() -> dict:
    return {int(row["id"], 16): str(row.get("chip", "")).lower()
            for row in json.loads(FACTS.read_text(encoding="utf-8"))["gpus"]}


def pair_chip(pair: dict) -> str:
    """A pair's chip: its board's in the facts table (a user's board, a lab board); a pair with
    no board, its tune's GPU class's ("tu102:68sm" -> "tu102"). A board the facts table does not
    know stays unknown (""), never inferred from the class."""
    board = pair.get("board") or pair.get("lab_board")
    if board:
        return chip_of_board(board)
    return chip(((pair.get("tune") or {}).get("key") or {}).get("gpu", ""))


def accepted_spread(mean: float, k: int) -> float:
    """The standard deviation of the drafts a round accepts of a chain of k, `mean` on average, each
    accepted as often as the others."""
    low, high = 0.0, 1.0
    for _ in range(50):
        p = (low + high) / 2
        low, high = (p, high) if sum(p**i for i in range(1, k + 1)) < mean else (low, p)
    of = [p**i * (1 - p) for i in range(k)] + [p**k]
    return math.sqrt(max(0.0, sum(i * i * x for i, x in enumerate(of)) - mean * mean))


def impossible_chains(tune: dict) -> tuple[list[str], list[str]]:
    """The sections where a tune says that chains which stop themselves yield more tokens a round
    than whole ones, by more than three standard errors: a stopped chain is the beginning of the
    whole one. First those where they do in their own run, which no text explains; then those where
    they do against the run of the fixed depth, which wrote another text (half the prompts are
    sampled, and a run of the same seeds writes the same text again): a price reads the share a
    floor leaves inside the run (spec/profile.cpp stopped_chains), so that is worth a note."""
    longest = max((i + 1 for cuts in (tune.get("chains") or {}).values() for cut in cuts
                   for i, n in enumerate(cut["rounds"]) if n), default=0)
    whole = {m["family"]: m for m in tune.get("measurements", [])
             if m["config"].split("+")[0] == f"mtp:{longest}" and m.get("rounds")}

    def more(stopped: float, n: int, fixed: float, rounds: int) -> bool:
        return stopped - fixed > 3 * math.hypot(accepted_spread(fixed - 1, longest) / math.sqrt(rounds),
                                                accepted_spread(stopped - 1, longest) / math.sqrt(n))

    own, other = [], []
    for family, cuts in (tune.get("chains") or {}).items():
        kept = [(cut["floor"], 1 + cut["accepted"] / sum(cut["rounds"]), sum(cut["rounds"]))
                for cut in cuts if sum(cut["rounds"])]
        for floor, stopped, n in kept[1:]:
            if more(stopped, n, *kept[0][1:]):
                own.append(f"{family}: {stopped:.2f} tokens a round where chains stop at {floor:g}, "
                           f"{kept[0][1]:.2f} at {kept[0][0]:g}")
                break
        if kept and family in whole:
            fixed, rounds = whole[family]["tokens"] / whole[family]["rounds"], whole[family]["rounds"]
            if more(kept[0][1], kept[0][2], fixed, rounds):
                other.append(f"{family}: {kept[0][1]:.2f} tokens a round in the chains' run, "
                             f"{fixed:.2f} at the fixed depth")
    return own, other


def pair_of(tune: dict, manifest: dict, target: str, quant: str, weights: list[str]) -> dict:
    """The registry's pair for one tune (src/spec/pairs.h MeasuredPair)."""
    # The same legacy suffix as spec::profile_from_json. --pair reads the tune directly.
    if re.search(r", [1-9][0-9]* requests slowed by the board's heat\Z", tune.get("settings", "")):
        raise SystemExit("thermal slowdown in saved timings, run spec-tune again after the board cools")
    shas = sorted(w.strip().lower() for w in weights if w.strip())
    if not shas or any(len(s) != 64 or any(c not in "0123456789abcdef" for c in s) for s in shas):
        raise SystemExit("--weights: the SHA-256 (64 hex) of every weight file")
    gpu = (tune.get("key") or {}).get("gpu", "")
    if not gpu:
        raise SystemExit("the tune names no GPU class (key.gpu)")
    # A tune that measured no drafter (none fitted beside the target, or the budget ran out before
    # one) says nothing of the pair: a start would take it for unmeasured anyway (pair_choice).
    if not any(m.get("config", "plain") != "plain" for m in tune.get("measurements", [])):
        raise SystemExit("the tune measured no drafter configuration: nothing to record")
    impossible, apart = impossible_chains(tune)
    if impossible:
        raise SystemExit("chains that stop themselves cannot yield more than whole ones: "
                         + "; ".join(impossible))
    if apart:
        print("the chains' run wrote an easier text than the fixed depth's: " + "; ".join(apart),
              file=sys.stderr)
    engine = (manifest.get("target") or {}).get("engine") or manifest.get("engine", "")
    if not engine:
        raise SystemExit("the manifest names no engine family")
    drafters = {}
    for d in manifest.get("drafters", []):
        if d.get("repo") and d.get("status") in ("embedded", "converted", "cached", "attached"):
            drafters[d["kind"]] = d["repo"] + ("@" + d["revision"] if d.get("revision") else "")
    # The lab's local paths (the artifact, a separate drafter's) are no part of what was measured.
    tune = json.loads(json.dumps(tune))
    tune.pop("artifact", None)
    for d in tune.get("drafters", []):
        d.pop("artifact", None)
    pair = {"target": ",".join(shas), "target_repo": f"{target} {quant}".strip(), "engine": engine,
            "target_bits": label_bits(quant), "generation": generation_of(gpu), "tune": tune}
    if drafters:
        pair["drafters"] = drafters
    if gpu in LAB_BOARDS:  # the board whose rates price the pair's rounds (spec/round_cost.h)
        pair["lab_board"] = LAB_BOARDS[gpu]
    return pair


@functools.lru_cache(maxsize=1)
def spec_engine() -> str:
    """The speculation engine's version a tune of today carries (src/spec/profile.h)."""
    text = (Path(__file__).resolve().parents[2] / "src" / "spec" / "profile.h").read_text("utf-8")
    return re.search(r'kSpecEngineVersion\s*=\s*"([^"]+)"', text).group(1)


def names_bits(word: str) -> bool:
    """Whether a word is a quantization label (src/core/quant_label.h quant_label_bits)."""
    return "bf16" in word or "f16" in word or "f32" in word or "fp4" in word or \
        re.search(r"(?:^|[-_])[it]?q[0-9]", word) is not None


# The words of a repository's name that say how its weights are stored, not which they are.
STORED_AS = frozenset("gguf mtp i1 ud awq gptq fp8 int4 int8 4bit 8bit imatrix dynamic".split())


def repo_model(repo: str) -> str:
    """The model a repository holds, by its name (src/spec/pairs.h repo_model)."""
    name = re.split(r"[@ ]", repo)[0].lower().rsplit("/", 1)[-1]
    prefix = re.match(r"[^-.0-9_]*_", name)  # "Qwen_Qwen3.8-27B": the owner of what was quantized
    name = name[prefix.end():] if prefix else name
    return "-".join(w for w in name.split("-") if w and w not in STORED_AS and not names_bits(w))


def without_outdated(pairs: list[dict]) -> list[dict]:
    """`pairs` without another engine version's records of a model that has one of today's."""
    def today(pair: dict) -> bool:
        return pair["tune"]["key"].get("engine") == spec_engine()

    def model(pair: dict) -> tuple:
        return pair.get("engine"), repo_model(pair.get("target_repo", ""))

    measured = {model(p) for p in pairs if today(p)}
    return [p for p in pairs if today(p) or model(p) not in measured]


def put_pair(pairs: list[dict], pair: dict) -> list[dict]:
    """`pairs` with `pair` in the place of one of the same target, generation and GPU class, and
    without another version's records of its model (without_outdated)."""
    same = lambda p: (p.get("target") == pair["target"] and p.get("generation") == pair["generation"]
                      and (p.get("tune") or {}).get("key", {}).get("gpu") == pair["tune"]["key"]["gpu"])
    kept = [p for p in pairs if not same(p)]
    # The weights' round facts are the target's and its drafters' (tools/spec/round_facts.py): a
    # new tune of the same pair keeps them; the lab board stays with its GPU class.
    # Only facts that price every mode the new tune measured: stale ones would drop its other
    # configurations from the choice (spec/pairs.cpp priced_steps); then none, and a warning.
    modes = {m.get("config", "plain").split(":")[0] for m in pair["tune"].get("measurements", [])} - {"plain"}
    for p in pairs:
        if (p.get("target") == pair["target"] and p.get("drafters") == pair.get("drafters")
                and "round_facts" in p and "round_facts" not in pair):
            if modes <= set(p["round_facts"].get("drafters", {})):
                pair["round_facts"] = p["round_facts"]
            else:
                print(f"{pair['target_repo']}: the earlier round facts do not price "
                      f"{sorted(modes - set(p['round_facts'].get('drafters', {})))}: none kept "
                      "(run tools/spec/round_facts.py)", file=sys.stderr)
        if same(p) and "lab_board" in p and "lab_board" not in pair:
            pair["lab_board"] = p["lab_board"]
    return without_outdated(kept + [pair])


def chip(gpu_class: str) -> str:
    return str(gpu_class or "").split(":")[0].lower()


def user_pair(doc: dict, run_id: str, registry: dict | None = None) -> dict:
    """The registry pair of a user's accepted spec run (tools/kit/measure.py --spec-tune), as
    --pair builds it from what the run recorded, refused unless tools/kit/validate.py calls it a
    registry candidate. Marked "user_kit", with the user's board instead of a lab board."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
    import validate  # noqa: PLC0415 (the kit's validator: the same rules the submission was read by)
    report = validate.validate(doc, registry=registry)
    if report["file"] != "accepted":
        raise SystemExit(f"the file is {report['file']}: nothing to take")
    spec = [(run, out) for run, out in zip(doc["runs"], report["runs"]) if run.get("mode") == "spec"
            and (not run_id or run.get("id") == run_id)]
    if len(spec) != 1:
        raise SystemExit(f"{len(spec)} spec run(s){' named ' + run_id if run_id else ''}: name one with --run ID")
    run, out = spec[0]
    if out.get("candidate") != "yes":
        raise SystemExit(f"{run.get('id')}: not a registry candidate ({out.get('candidate')}); "
                         "validate.py RUN.json says why")
    target, manifest = run["target"], run["manifest"]
    tune = json.loads(json.dumps(run["profile"]))
    measured = {k for m in tune.get("measurements", []) if m.get("config", "plain") != "plain"
                for k in validate.kinds_of(m["config"])}
    drafters = []
    for d in manifest.get("drafters", []):
        if d.get("kind") in measured and d.get("repo") == "other":
            raise SystemExit(f"the {d['kind']} drafter is not one the registry declares: no pair")
        drafters.append({**d, "repo": d.get("repo") if d.get("repo") != "other" else ""})
    pair = pair_of(tune, {"target": manifest.get("target", {}), "drafters": drafters},
                   f"{run['repo']}@{target['revision']}", run["quant"],
                   [w["sha256"] for w in target["weights"]])
    # The user's board, never a lab board's rates: another board of the class is priced by its own.
    pair.pop("lab_board", None)
    device = str(((doc.get("card") or {}).get("smi") or {}).get("pci.device_id") or "")
    if re.fullmatch(r"0x[0-9A-Fa-f]{8}", device):
        pair["board"] = "0x" + device[2:6].upper()
    pair["user_kit"] = {"kit": doc.get("kit"), "schema": doc.get("schema"), "created": doc.get("created"),
                        "ninferno": doc.get("ninferno"), "card": doc["card"]["smi"].get("name"),
                        "measured_on": (run.get("publish") or {}).get("measured_on", "")}
    return pair


def put_user_pair(registry: dict, user: dict, pair: dict) -> None:
    """`pair` into `user` (the user pairs' file, {"version", "user_pairs"}: not the registry, which
    the engine embeds and whose hash a manifest records; a user's entry is recorded, never served),
    in the place of one of the same target, GPU class and board; refused where a lab pair of the
    target in `registry` was measured on the same chip."""
    gpu = pair["tune"]["key"]["gpu"]
    mine = pair_chip(pair)
    if not mine:
        raise SystemExit("the user's chip is unknown (no board in the facts table, no GPU class): "
                         "a lab pair of the same chip cannot be ruled out")
    for p in registry.get("pairs", []):
        # The chip, never the board: a 2080 Ti Rev. A (0x1E07) and the non-A (0x1E04) are both TU102.
        if p.get("target") == pair["target"] and mine and pair_chip(p) == mine:
            raise SystemExit(f"the lab measured this target on {p['tune']['key']['gpu']} ({mine}): its "
                             "measurement stands")
    same = lambda p: (p.get("target") == pair["target"] and p["tune"]["key"]["gpu"] == gpu
                      and p.get("board") == pair.get("board"))
    user["user_pairs"] = [p for p in user.get("user_pairs", []) if not same(p)] + [pair]
    user["version"] = int(user.get("version", 0)) + 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?")
    parser.add_argument("published", type=Path, nargs="?")
    parser.add_argument("--registry", type=Path,
                        default=Path(__file__).resolve().parents[2] / "src/spec/data/drafter_registry.json")
    parser.add_argument("--requires", default="")
    parser.add_argument("--fallback", action="store_true")
    parser.add_argument("--load", action="store_true")
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--create-from", default="")
    parser.add_argument("--restamp", action="store_true")
    parser.add_argument("--backfill-quant", action="store_true")
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--target", default="")
    parser.add_argument("--quant", default="")
    parser.add_argument("--weights", default="")
    parser.add_argument("--from-user-run", type=Path)
    parser.add_argument("--accept-user", action="store_true")
    parser.add_argument("--run", default="")
    parser.add_argument("--user-pairs", type=Path, default=Path(__file__).resolve().parent / "user_pairs.json")
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    before = copy.deepcopy(registry)
    if args.restamp:
        write_registry(registry, before, args.registry)
        print(f"{args.registry}: version {registry.get('version')}")
        return 0
    if args.backfill_quant:
        named = 0
        for m in registry.get("models", []):
            out = []
            for p in m.get("profiles", []):
                # Named again from measured_on: a name read wrongly before is corrected.
                bare = {k: v for k, v in p.items() if k not in ("measured_repo", "quant")}
                repo, q = measured_of(bare)
                fixed = with_measured(bare, repo, q)
                named += fixed != p
                out.append(fixed)
            m["profiles"] = out
        write_registry(registry, before, args.registry)
        print(f"{args.registry}: {named} profile(s) renamed their measured repository and quantization, version {registry.get('version')}")
        return 0
    if args.from_user_run is not None:
        if not args.accept_user:
            parser.error("--from-user-run needs --accept-user: a submission is evidence; a maintainer "
                         "who read validate.py's report takes it")
        pair = user_pair(json.loads(args.from_user_run.read_text(encoding="utf-8")), args.run, registry)
        user = (json.loads(args.user_pairs.read_text(encoding="utf-8")) if args.user_pairs.exists()
                else {"note": "Users' spec-tunes (tools/kit, registry_add.py --from-user-run): recorded "
                              "for the lab to reproduce, never served (the engine reads "
                              "src/spec/data/drafter_registry.json only).", "version": 0, "user_pairs": []})
        put_user_pair(registry, user, pair)
        with open(args.user_pairs, "w", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps(user, indent=2, ensure_ascii=False) + "\n")
        print(f"{pair['target_repo']}: user pair on {pair['generation']} ({pair['tune']['key']['gpu']}"
              f"{', board ' + pair['board'] if pair.get('board') else ''}) into {args.user_pairs.name}, "
              f"{len(user['user_pairs'])} user pair(s): a candidate for a maintainer's PR (recorded, "
              "not served)")
        return 0
    if args.pair is not None:
        if args.manifest is None or not args.target or not args.weights:
            parser.error("--pair needs --manifest, --target and --weights")
        pair = pair_of(json.loads(args.pair.read_text(encoding="utf-8")),
                       json.loads(args.manifest.read_text(encoding="utf-8")), args.target, args.quant,
                       args.weights.split(","))
        registry["pairs"] = put_pair(registry.get("pairs", []), pair)
        write_registry(registry, before, args.registry)
        print(f"{pair['target_repo']}: pair on {pair['generation']} ({pair['tune']['key']['gpu']}), "
              f"{len(registry['pairs'])} pair(s), version {registry.get('version')}")
        return 0
    if args.model is None or args.published is None:
        parser.error("MODEL_ID and PUBLISHED.json are required (or --restamp, --pair)")
    profile = json.loads(args.published.read_text(encoding="utf-8"))
    if args.load:
        entry = next((m for m in registry["models"] if m["id"] == args.model), None)
        if entry is None:
            raise SystemExit(f"no registry entry {args.model}")
        if args.requires:
            profile["requires"] = [r for r in args.requires.split(",") if r]
        profiles = entry.get("profiles", [])
        template = args.create_from or "*"
        # The quantization the table was measured on (--quant, else its measured_on's): only that
        # quantization's profile takes it (merge_load).
        load_repo, load_quant = measured_of({"measured_on": profile.get("load_measured_on") or
                                             profile.get("measured_on", "")})
        quant = args.quant or load_quant
        if (args.create or args.create_from) and not any(
                p.get("gpu_class") == profile["gpu_class"] and
                sorted(p.get("requires") or []) == sorted(profile.get("requires") or []) and
                (not profile.get("applies_to") or
                 sorted(p.get("applies_to") or []) == sorted(profile["applies_to"])) and
                (p.get("quant") or "").lower() in ("", quant.lower())
                for p in profiles):
            made = created_profile(args.model, profiles, registry.get("pairs", []), template,
                                   f"{args.target} {args.quant}".strip(), profile)
            # Made from another's choices: it names no measurement of its own (quant,
            # measured_repo); merge_load gives it the table as a profile that names none.
            entry["profiles"] = profiles = put(profiles, made)
        if profile.get("load_partial"):
            print(f"warning: {args.published} is a partial load table (a concurrency spec-tune "
                  f"could not decide: {profile.get('load_measured_on', '')}); the profiles keep "
                  f"\"load_partial\": true", file=sys.stderr)
        changed = merge_load(profiles, profile, args.fallback, quant, load_repo)
        if changed == 0:
            raise SystemExit(f"{args.model}: no profile for {profile['gpu_class']} with requires "
                             f"{profile.get('requires') or []} measured on {quant or 'no named'} "
                             "quantization (--quant LABEL names it)")
        write_registry(registry, before, args.registry)
        print(f"{args.model}: load {profile['load']} in {changed} profile(s)")
        return 0
    if args.requires:
        profile["requires"] = [r for r in args.requires.split(",") if r]
    if profile.get("gpu_class") != "*":
        repo, quant = measured_of(profile)
        profile = with_measured(profile, repo, args.quant or quant)
    entry = next((m for m in registry["models"] if m["id"] == args.model), None)
    if entry is None:
        raise SystemExit(f"no registry entry {args.model}")
    names = {d["name"] for d in entry.get("drafters", [])}
    names |= {f"{d['name']}.{v}" for d in entry.get("drafters", []) for v in d.get("variants", [])}
    served = profile.get("served", {})
    checked = [(k, profile.get(k, {})) for k in ("default", "non_thinking", "thinking")]
    checked += [("served " + k, served[k]) for k in ("default", "non_thinking", "thinking") if k in served]
    portable = profile.get("portable", {})
    checked += [("portable " + k, portable[k]) for k in ("default", "non_thinking", "thinking") if k in portable]
    checked += [("fit_fallback", profile["fit_fallback"])] if "fit_fallback" in profile else []
    for key, choice in checked:
        if choice.get("config", "plain") != "plain" and choice.get("drafter") not in names | {"ngram"}:
            raise SystemExit(f"{key} runs drafter {choice.get('drafter')!r}, which {args.model} does not declare")
    variants = sorted({c["drafter"] for _, c in checked
                       if c.get("config", "plain") != "plain" and "." in c.get("drafter", "")})
    if variants:
        profile["requires"] = sorted(set(profile.get("requires") or []) | set(variants))
    # A re-tune keeps the bounds measured under load (src/spec/profile.h, "load") of the profile
    # it replaces: spec-tune --publish does not measure them. Only a table measured with the same
    # drafter kind: another kind's bounds would sit on a drafter they were not measured for (and
    # --fallback would spread them to "*").
    key = lambda p: (p.get("gpu_class"), sorted(p.get("applies_to") or []),
                     sorted(p.get("requires") or []))
    for old in entry.get("profiles", []):
        if ("load" in old and "load" not in profile and key(old) == key(profile)
                and same_measurement(old, profile)):
            if kind(old) == kind(profile):
                profile.update({k: old[k] for k in LOAD_KEYS if k in old})
            else:
                print(f"warning: the replaced {old.get('gpu_class')} profile's load table "
                      f"{old['load']} was measured with {kind(old)}, the new default runs "
                      f"{kind(profile)}: dropped (measure one with ninferno spec-tune --load and "
                      "merge it with --load)", file=sys.stderr)
    profiles = put(entry.get("profiles", []), profile)
    if args.fallback:
        star = fallback_of(profile)
        # A source without a load table keeps the one the "*" profile it replaces had, when that
        # was measured with the same drafter kind (a "*" profile without bounds runs its C=1
        # choices unbounded under load, and every class without a table borrows none: gb203
        # Gemma 4 31B at C=4, 132 tok/s against 164 plain).
        old = next((p for p in profiles if key(p) == key(star)), None)
        if "load" not in star and old is not None and "load" in old:
            if kind(old) == kind(star):
                star.update({k: old[k] for k in LOAD_KEYS if k in old})
            else:
                print(f"warning: the * profile's load table {old['load']} was measured with "
                      f"{kind(old)}, the new * default runs {kind(star)}: dropped (measure one with "
                      "ninferno spec-tune --load and merge it with --load --fallback)", file=sys.stderr)
        profiles = put(profiles, star)
    entry["profiles"] = profiles
    write_registry(registry, before, args.registry)
    print(f"{args.model}: {len(profiles)} profile(s); {profile.get('gpu_class')} default "
          f"{profile.get('default', {}).get('config')}" + (" (and the * fallback)" if args.fallback else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
