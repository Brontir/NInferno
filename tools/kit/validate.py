#!/usr/bin/env python3
"""Validate a user measurement kit result (docs/maintainer/user-measurement-kit.md): the stated
rejection rules, then predicted against measured per accepted metric and what it would confirm or
contradict.

    python3 tools/kit/validate.py RUN.json [RUN.json ...] [--json] [--tolerance 0.10]
        [--releases FILE] [--any-build]

A submission is evidence for a maintainer, never a change: a contradiction names the estimate it
disagrees with, and the model is changed only after it is reproduced, from facts, never by fitting.
A submitted file is untrusted input (docs/maintainer/validation-protocol.md): it is read as JSON
only, under a size cap, and refused with an unknown schema version or key; nothing of it is
executed or imported. Exit 1 when any file is rejected.
"""
import argparse
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

SCHEMA_MAJOR = "ninferno-user-run/1"
# The minors of major 1 this validator knows (1.4: the build's identity, the switch
# and KLD runs; 1.5: a KLD run's pair and worst tokens).
# A newer minor is refused until the validator learns it: it may carry keys nobody read.
SCHEMA_MINORS = (0, 1, 2, 3, 4, 5)
# A file larger than this is refused before it is parsed (a --full run of the whole model set is
# estimated at about 40 MB, most of it telemetry; no such file measured yet).
MAX_FILE_BYTES = 64 << 20
# A token the measured pair likes best may lie this far under the reference's best (the bar of
# tests/test_fast_against_exact_real.cpp, set before its runs).
WORST_TOKEN_NATS = 3.0
# The keys a file and its runs may hold (measure.py writes no others); an unknown one is refused.
TOP_KEYS = {"schema", "kit", "created", "ninferno", "host", "card", "runs", "budget"}
KIT_KEYS = {"version", "models_version", "models_sha256", "models_file"}
NINFERNO_KEYS = {"version", "build", "engine"}
RUN_KEYS = {"id", "repo", "quant", "mode", "error", "fetch_beside"}
MODE_KEYS = {
    "plain": {"flags", "plan", "passes"},
    "switch": {"flags", "plan", "passes", "kv", "activations", "context"},
    "hard50": {"set_sha256", "served", "hard50"},
    "spec": {"plan", "manifest", "target", "configs", "profile", "publish", "processes_before",
             "processes_after", "telemetry"},
    "routes": {"passes", "shapes"},
    "kld": {"reference", "terms"},
}
RELEASES = Path(__file__).resolve().parent / "releases.json"
RELEASES_SCHEMA = "ninferno-kit-releases/1"
# The stated rules' numbers (the design note's table; change them there first).
IDLE_UTIL_MAX = 5.0            # % median utilization in the idle window before a pass (R2)
IDLE_MEM_GROWTH_MIB = 256.0    # memory.used growth across the idle window (R2)
REPEAT_MEDIANS = 0.05          # two passes' medians apart (R5)
REPEAT_SPREAD = 0.10           # one pass's min..max over its median (R5)
DEPTH_MATCH = 0.05             # measured prompt tokens against the plan's depth (R7)
TOLERANCE = 0.10               # predicted against measured: confirm within, contradict outside
REJECT_REASONS = ("hw_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown",
                  "sw_thermal_slowdown")
RECORD_REASONS = ("sw_power_cap",)
# A route sweep compares routes against each other, each problem's routes timed within seconds; the
# software thermal slowdown a consumer card reaches in a tune of many minutes (RTX 4070 Ti: every
# pass of two models, 04.11) moves them together. Its passes are held to each other instead (RT3,
# REPEAT_MEDIANS); a hardware slowdown still rejects a pass.
ROUTE_REJECT_REASONS = tuple(r for r in REJECT_REASONS if r != "sw_thermal_slowdown")


def active(value):
    return isinstance(value, str) and value.strip().lower() == "active"


def window_indices(tel, name_prefix):
    """The sample indices inside the marks whose name starts with `name_prefix`."""
    t = tel.get("t") or []
    out = []
    for mark in tel.get("marks") or []:
        if mark["name"].startswith(name_prefix):
            out += [i for i, x in enumerate(t) if mark["start"] <= x < mark["end"]]
    return sorted(set(out))


def window_load(passes, metric):
    """The median SM clock (MHz) and power draw (W) over the metric's windows of `passes`, each None
    when no sample fell inside one: the clock a speed was measured at (a long prefill runs into the
    power limit, which a short one finishes before the limiter acts). Only the windows of the
    requests the speed counts: request i of a kind is window "<kind> i" (measure.timed), and an
    excluded one is left out as the speed leaves it out."""
    clock, power = [], []
    for p in passes:
        tel = p.get("telemetry") or {}
        columns = tel.get("columns") or {}
        instant = columns.get("power.draw.instant") or []
        draw = "power.draw.instant" if any(isinstance(v, float) for v in instant) else "power.draw"
        mine = [r for r in p.get("requests") or [] if r.get("kind") == metric]
        excluded = {f"{metric} {i}" for i, r in enumerate(mine) if "excluded" in r}
        kept = dict(tel, marks=[m for m in tel.get("marks") or [] if m["name"] not in excluded])
        for i in window_indices(kept, metric):
            for name, out in (("clocks.sm", clock), (draw, power)):
                values = columns.get(name) or []
                if i < len(values) and isinstance(values[i], float):
                    out.append(values[i])
    return (round(statistics.median(clock)) if clock else None,
            round(statistics.median(power)) if power else None)


def reasons_in(tel, indices):
    """The event reasons active at any of the samples; None when unknown (no reason fields, or no
    sample inside the window): never a pass by itself."""
    prefix = tel.get("reason_fields")
    if not prefix or not indices:
        return None
    found, seen = set(), False
    for reason in REJECT_REASONS + RECORD_REASONS + ("applications_clocks_setting",):
        column = (tel.get("columns") or {}).get(f"{prefix}.{reason}") or []
        values = [column[i] for i in indices if i < len(column)]
        seen = seen or any(isinstance(v, str) for v in values)
        if any(active(v) for v in values):
            found.add(reason)
    # Every sample N/A: the reasons were not read in this window.
    return found if seen else None


def pass_rules(p):
    """R2, R3 and R6 for one pass: (rejected rule or None, notes, reasons per metric)."""
    if p.get("error"):
        return "R6 a pass with an error", [], {}
    tel = p.get("telemetry") or {}
    notes = []
    idle = window_indices(tel, "idle")
    columns = tel.get("columns") or {}

    def column(name):
        values = columns.get(name) or []
        return [values[i] for i in idle if i < len(values) and isinstance(values[i], float)]
    util, mem = column("utilization.gpu"), column("memory.used")
    # The process list counts under TCC/Linux; under WDDM it lists the desktop's processes too
    # (informative false): there R2 reads the idle window only.
    for when in ("processes_before", "processes_after"):
        apps = p.get(when) or {}
        if apps.get("informative") and apps.get("others"):
            return f"R2 {apps['others']} other compute process(es) on the card", notes, {}
    if util and statistics.median(util) > IDLE_UTIL_MAX:
        return f"R2 idle utilization {statistics.median(util):.0f} % > {IDLE_UTIL_MAX:.0f} %", notes, {}
    if len(mem) >= 2 and mem[-1] - mem[0] > IDLE_MEM_GROWTH_MIB:
        return f"R2 memory grew {mem[-1] - mem[0]:.0f} MiB in the idle window", notes, {}
    if not util:
        notes.append("no idle samples: R2 by the process list only")
    per_metric = {}
    for metric in ("prefill", "decode"):
        found = reasons_in(tel, window_indices(tel, metric))
        if found is None:
            notes.append(f"{metric}: no clock event reasons in its window: R3 unknown")
        per_metric[metric] = found
    return None, notes, per_metric


def card_rules(doc):
    """R1 and R4 for the file: (rejected or None, capped marks)."""
    card = doc.get("card") or {}
    smi = card.get("smi") or {}
    plan_device = card.get("plan_device") or {}
    if not plan_device.get("name") or not smi.get("name"):
        return "R1 unknown: the plan's or nvidia-smi's name of the card is missing", []
    if plan_device["name"] != smi["name"]:
        return f"R1 the plan priced {plan_device['name']}, nvidia-smi names {smi['name']}", []
    capped = []
    limit, default = smi.get("enforced.power.limit") or smi.get("power.limit"), smi.get("power.default_limit")
    if isinstance(limit, float) and isinstance(default, float) and limit < default - 1:
        capped.append(f"power limit {limit:.0f} W below the default {default:.0f} W")
    app, app_default = smi.get("clocks.applications.graphics"), smi.get("clocks.default_applications.graphics")
    if isinstance(app, float) and isinstance(app_default, float) and app < app_default:
        capped.append(f"application clocks {app:.0f} below the default {app_default:.0f} MHz")
    if active((smi.get("reasons_now") or {}).get(f"{smi.get('reason_fields')}.applications_clocks_setting")):
        capped.append("a locked clock (applications clocks setting)")
    if (doc.get("host") or {}).get("on_battery"):
        capped.append("on battery")
    return None, capped


def card_unknowns(smi):
    """What R4 could not check (the fields N/A on this card or driver)."""
    out = []
    if not isinstance(smi.get("power.default_limit"), float):
        out.append("the power limit's default")
    if not isinstance(smi.get("clocks.default_applications.graphics"), float):
        out.append("the application clocks")
    return out


def power_unknown(doc):
    """Whether the power source could not be told (a battery whose state is unknown)."""
    host = doc.get("host") or {}
    return "on_battery" not in host or host.get("on_battery") is None


def metric_values(p, metric):
    m = (p.get("measured") or {}).get(metric) or {}
    return m.get("median"), m.get("min"), m.get("max"), m.get("prompt_tokens")


# --- Speculation (S1-S6) and hard50 (H1-H3): the design note's tables; change them there first. ---

HERE = Path(__file__).resolve().parent
REGISTRY = HERE.parents[1] / "src/spec/data/drafter_registry.json"
HARD_REFERENCE = HERE / "hard50_reference.json"
ACCEPT_TOLERANCE = 0.10   # pooled tokens a round against the lab cards' median (S5)
ACCEPT_MIN_CARDS = 1      # lab cards a configuration's reference needs (S5): the tokens a round are no card's
ROUND_TOLERANCE = 0.10    # measured R(k) against the plan's round_cost (S6)
PLAIN_STEADY = 0.05       # the tune's plain decode across its sections (S4)
HARD_SDS = 2.0            # binomial standard deviations below the lab's lowest card (H3)
HARD_MIN_CARDS = 3        # lab cards the item-by-item comparison needs (H3)
FACTS_WORDS = "priced from the weights' bytes"


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def settings_items(text):
    """A tune's settings ("max context 4096, prefill chunk 1024, KV bf16, greedy, wait spin") as a
    set of items; `acceptance` drops the wait mode (it moves the clock, never a token)."""
    return {s.strip() for s in str(text or "").split(",") if s.strip()}


def acceptance_settings(text):
    return {s for s in settings_items(text) if not s.startswith("wait")}


def sections_of(measurements):
    """The corpus sections plain decode measured. Not their prompt counts: a lab pair adds up its
    runs, and an engine key has one corpus."""
    return {m.get("family") for m in measurements
            if m.get("config") == "plain" and (m.get("tokens") or 0) > 0}


def pooled_tokens_per_round(measurements, label, sections):
    """Tokens a round of `label` over `sections`, pooled ((accepted + rounds) / rounds, as
    spec::aggregate); None when a section is missing or has no round."""
    accepted = rounds = 0
    for family in sections:
        rows = [m for m in measurements if m.get("config") == label and m.get("family") == family]
        if not rows or not sum(m.get("rounds") or 0 for m in rows):
            return None
        accepted += sum(m.get("accepted") or 0 for m in rows)
        rounds += sum(m.get("rounds") or 0 for m in rows)
    return (accepted + rounds) / rounds if rounds else None


def section_tokens_per_round(measurements, label, family):
    return pooled_tokens_per_round(measurements, label, [family])


def round_costs(measurements):
    """What a round costs by configuration label, in plain decode steps: per section a round's
    seconds over plain decode's seconds a token, the mean over the sections plain decode measured
    too (spec::profile_round_costs, src/spec/pairs.cpp)."""
    plain, rounds = {}, {}
    for m in measurements:
        if m.get("config") == "plain":
            if (m.get("tokens") or 0) > 0:
                s = plain.setdefault(m.get("family"), [0.0, 0.0])
                s[0] += m.get("seconds") or 0
                s[1] += m.get("tokens") or 0
        elif (m.get("rounds") or 0) > 0:
            r = rounds.setdefault((m.get("config"), m.get("family")), [0.0, 0.0])
            r[0] += m.get("seconds") or 0
            r[1] += m.get("rounds") or 0
    sums = {}
    for (label, family), (seconds, n) in rounds.items():
        p = plain.get(family)
        if not p or p[0] <= 0:
            continue
        s = sums.setdefault(label, [0.0, 0])
        s[0] += (seconds / n) / (p[0] / p[1])
        s[1] += 1
    return {label: s[0] / s[1] for label, s in sums.items()}


def chip_of(gpu_class):
    return str(gpu_class or "").split(":")[0].lower()


# The drafter kinds a configuration's mode drafts with (spec::drafter_kind_mode, pairs.cpp): an
# "mtp:K" label runs a Gemma 4 assistant or a NemotronH sidecar where the target has one.
MODE_KINDS = {"mtp": ("mtp", "gemma4_assistant", "nemotron_h_mtp")}


def kinds_of(label):
    mode = str(label).split(":")[0]
    return MODE_KINDS.get(mode, (mode,))


def drafter_matches(pair, manifest, label):
    """The pair drafted `label` with the drafter the user's manifest attached: each separate
    drafter of the label's mode by the same repo@revision (an embedded MTP head is the target's
    own)."""
    for kind in kinds_of(label):
        wanted = (pair.get("drafters") or {}).get(kind)
        if not wanted:
            continue
        mine = [d for d in (manifest or {}).get("drafters", []) if d.get("kind") == kind
                and d.get("repo") not in (None, "", "other")]
        if not any(f"{d['repo']}@{d.get('revision', '')}" == wanted for d in mine):
            return False
    return True


def unrecordable_drafters(manifest, labels):
    """The measured modes' separate drafters the manifest could not name (a repository the
    registry does not declare: recorded as "other")."""
    kinds = {k for label in labels for k in kinds_of(label)}
    return sorted({d.get("kind") for d in (manifest or {}).get("drafters", [])
                   if d.get("kind") in kinds and d.get("repo") == "other"})


def lab_pairs(registry, run):
    """The lab's pairs of the run's target (by its weights' SHA-256), of the tune's engine key."""
    weights = ((run.get("target") or {}).get("weights")) or []
    key = ",".join(sorted(w.get("sha256", "") for w in weights))
    engine = ((run.get("profile") or {}).get("key") or {}).get("engine")
    return [p for p in (registry or {}).get("pairs", [])
            if key and p.get("target") == key and not p.get("user_kit")
            and ((p.get("tune") or {}).get("key") or {}).get("engine") == engine]


def prediction_kind(speculation, label, pairs, user_class):
    """What the plan's round cost for `label` is: the facts, the facts raised by a lab card's
    measurement, or a lab measurement (which card's, the source says: this class's own pair, a
    generation's agreeing cards, a sibling quantization or a generation ratio)."""
    source = str((speculation or {}).get("source") or "")
    if FACTS_WORDS in source:
        raised = source.split("bytes:", 1)[1] if "bytes:" in source else ""
        if any(part.strip().split(" ")[0] == label for part in raised.split(",")):
            return "the facts' R(k) raised to a lab card's measurement (" + raised.strip() + ")"
        return "the facts' R(k)"
    return "a lab measurement, not the facts (" + (source or "no source") + ")"


def spec_speed_gate(doc, run, capped):
    """S2-S4 for the round cost: None when it may be judged, else why not (rejected or not used)."""
    profile = run.get("profile") or {}
    plain = [m.get("tok_s") for m in profile.get("measurements", [])
             if m.get("config") == "plain" and isinstance(m.get("tok_s"), (int, float)) and m["tok_s"] > 0]
    if len(plain) >= 2 and (max(plain) - min(plain)) / min(plain) > PLAIN_STEADY:
        return f"rejected: S4 the tune's plain decode {(max(plain) - min(plain)) / min(plain) * 100:.1f} % apart across its sections"
    for when in ("processes_before", "processes_after"):
        apps = run.get(when) or {}
        if apps.get("informative") and apps.get("others"):
            return f"rejected: S3 {apps['others']} other compute process(es) on the card"
    tel = run.get("telemetry") or {}
    found = reasons_in(tel, window_indices(tel, "spec-tune"))
    if found and found & set(REJECT_REASONS):
        return "rejected: S3 " + ",".join(sorted(found & set(REJECT_REASONS))) + " during the tune"
    if capped:
        return "not used: the card is capped"
    if found is None:
        return "not used: S3 unknown (no clock event reasons in the tune's window)"
    if power_unknown(doc):
        return "not used: the power source (AC or battery) is unknown"
    return None


def judge_spec(doc, run, out, capped, registry, tolerance):
    profile, publish = run.get("profile"), run.get("publish")
    if not isinstance(profile, dict) or not isinstance(publish, dict):
        out["notes"].append("rejected: S1 no tune (spec-tune did not publish)")
        out["candidate"] = "no: no tune"
        return
    measurements = profile.get("measurements") or []
    sections = sections_of(measurements)
    labels = sorted({m.get("config") for m in measurements if m.get("config") not in (None, "plain")})
    partial = [d.get("name") for d in profile.get("drafters", []) if d.get("status") == "untested"]
    skipped = profile.get("skipped") or []
    if partial or skipped:
        out["notes"].append("S1 partial tune (judged on what it measured, no registry candidate): "
                            + "; ".join(([f"untested {', '.join(partial)}"] if partial else [])
                                        + ([f"skipped {', '.join(skipped)}"] if skipped else [])))
    pairs = lab_pairs(registry, run)
    target = run.get("target") or {}
    if not target.get("weights"):
        out["notes"].append("S2 the target's weights were not recorded: no lab pair can be named")
    elif not pairs:
        out["notes"].append("S5 no lab pair of this target (its weights) and engine key: no reference")
    if any(w.get("blob_matches") is False for w in target.get("weights", [])):
        out["notes"].append("S2 a weight file's bytes differ from its hub blob name (a modified or "
                            "corrupted download): judged by its own bytes")
    same_settings = [p for p in pairs if acceptance_settings((p.get("tune") or {}).get("settings"))
                     == acceptance_settings(profile.get("settings"))]
    if pairs and not same_settings:
        out["notes"].append("S2 the tune's settings differ from the lab pairs': no reference")
    gate = spec_speed_gate(doc, run, capped)
    speculation = (run.get("plan") or {}).get("speculation") or {}
    predicted_costs = speculation.get("round_cost") or {}
    measured_costs = round_costs(measurements)
    user_class = (profile.get("key") or {}).get("gpu")
    contradicted = unmeasured = False
    for label in labels:
        row = {"metric": f"acceptance {label}", "status": "accepted"}
        user_t = pooled_tokens_per_round(measurements, label, sections)
        measured_it = [p for p in same_settings
                       if pooled_tokens_per_round(p["tune"]["measurements"], label, sections_of(p["tune"]["measurements"]))]
        same_drafter = [p for p in measured_it if drafter_matches(p, run.get("manifest"), label)]
        refs = [p for p in same_drafter if sections_of(p["tune"]["measurements"]) == sections
                and pooled_tokens_per_round(p["tune"]["measurements"], label, sections)]
        lab_t = [pooled_tokens_per_round(p["tune"]["measurements"], label, sections) for p in refs]
        if user_t is None:
            row["status"] = "rejected: S1 a section without a round"
            unmeasured = True
        elif len(lab_t) < ACCEPT_MIN_CARDS:
            if not pairs or not same_settings:
                why = "no lab pair to compare with"
            elif not measured_it:
                why = "the lab measured no " + label
            elif not same_drafter:
                why = "the lab measured " + label + " with another drafter (repo@revision)"
            elif len(lab_t) < len(same_drafter):
                why = "the lab measured other sections"
            else:
                why = f"fewer than {ACCEPT_MIN_CARDS} lab card(s)"
            row["status"] = "accepted"
            row["verdict"] = f"no reference: {why}"
            row["measured"] = round(user_t, 3)
        else:
            ref = statistics.median(lab_t)
            ratio = user_t / ref
            row.update({"predicted": round(ref, 3), "measured": round(user_t, 3), "ratio": round(ratio, 3)})
            worst = max(abs(section_tokens_per_round(measurements, label, f)
                            / statistics.median([section_tokens_per_round(p["tune"]["measurements"], label, f)
                                                 for p in refs]) - 1) for f in sections)
            row.setdefault("notes", []).append(f"lab cards {len(lab_t)}, {min(lab_t):.3f}..{max(lab_t):.3f}; "
                                               f"worst section {worst * 100:.1f} % off")
            entry = f"the registry pairs' acceptance ({run.get('repo')} {run.get('quant')}, {label}, tokens a round)"
            if abs(ratio - 1) <= ACCEPT_TOLERANCE:
                row["verdict"] = "confirms " + entry
            else:
                row["verdict"] = "contradicts " + entry
                contradicted = True
        out["metrics"].append(row)
    for label in labels:
        row = {"metric": f"round cost {label}", "predicted": predicted_costs.get(label)}
        measured = measured_costs.get(label)
        if gate and gate.startswith("rejected"):
            row["status"] = gate
        elif measured is None:
            row["status"] = "rejected: S6 no section with both plain decode and rounds"
        else:
            row["status"] = "accepted"
            row["measured"] = round(measured, 3)
            if not isinstance(row["predicted"], (int, float)) or row["predicted"] <= 0:
                row["verdict"] = ("no prediction: the plan's resolved profile does not price " + label
                                  + " (deeper than the portable depth, or another drafter's profile)")
            else:
                ratio = measured / row["predicted"]
                row["ratio"] = round(ratio, 3)
                entry = (f"{prediction_kind(speculation, label, pairs, user_class)} for this "
                         f"{doc['card'].get('smi', {}).get('name')} ({run.get('repo')} {run.get('quant')}, {label})")
                if gate:
                    row["verdict"] = gate
                elif abs(ratio - 1) <= tolerance:
                    row["verdict"] = "confirms " + entry
                else:
                    row["verdict"] = "contradicts " + entry
        out["metrics"].append(row)
    if partial or skipped:
        out["candidate"] = "no: partial tune"
    elif not target.get("weights") or not run.get("manifest"):
        out["candidate"] = "no: the target's identity or the manifest was not recorded"
    elif unmeasured:
        out["candidate"] = "no: a configuration without a round in a section"
    elif unrecordable_drafters(run.get("manifest"), labels):
        out["candidate"] = ("no: a measured drafter the registry does not declare ("
                            + ", ".join(unrecordable_drafters(run.get("manifest"), labels)) + ")")
    elif contradicted:
        out["candidate"] = "no: an acceptance contradicts the lab pairs"
    elif pairs and not same_settings:
        out["candidate"] = "no: the tune's settings differ from the lab pairs'"
    else:
        out["candidate"] = "yes"


def judge_hard50(run, out, reference):
    h = run.get("hard50") or {}
    if h.get("questions") != 50 or (h.get("errors") or 0) > 0 or not isinstance(h.get("correct"), int):
        out["metrics"].append({"metric": "hard50", "status": "rejected: H1 not 50 answered questions "
                               f"({h.get('questions')} questions, {h.get('errors')} errors)"})
        return
    row = {"metric": "hard50", "status": "accepted", "measured": h["correct"]}
    out["metrics"].append(row)
    if not reference or run.get("set_sha256") != reference.get("set_sha256"):
        row["verdict"] = "no reference: H2 the question set differs from the reference's (or was not recorded)"
        return
    lab = ((reference.get("models") or {}).get(f"{run.get('repo')} {run.get('quant')}")) or []
    if not lab:
        row["verdict"] = "no reference: the lab has no hard50 run of this model"
        return
    counts = [r["correct"] for r in lab]
    p = statistics.median(counts) / 50
    sd = (50 * p * (1 - p)) ** 0.5
    low = min(counts) - HARD_SDS * sd
    row["predicted"] = statistics.median(counts)
    row.setdefault("notes", []).append(f"lab {len(counts)} card(s), {min(counts)}..{max(counts)} of 50; "
                                       f"below the lab under {low:.1f}")
    below = h["correct"] < low
    wrong = h.get("wrong")
    if isinstance(wrong, list) and len(lab) >= HARD_MIN_CARDS and all("wrong" in r for r in lab):
        union = set().union(*(set(r["wrong"]) for r in lab))
        flips = sorted(set(wrong) - union)
        lab_flips = [len(set(r["wrong"]) - set().union(*(set(o["wrong"]) for o in lab if o is not r)))
                     for r in lab]
        limit = 2 * max(lab_flips) + 2
        row["notes"].append(f"{len(flips)} question(s) every lab card answered right answered wrong "
                            f"here (a lab card against the others: at most {max(lab_flips)}; below the lab "
                            f"over {limit})")
        below = below or len(flips) > limit
    entry = f"the lab's hard50 of {run.get('repo')} {run.get('quant')}"
    row["verdict"] = ("below " + entry + ": a gross failure (a broken kernel, template or download)"
                      if below else "consistent with " + entry)


# Route families by the activations they compute with (tools/bench/regret_collect.py): an a16 case
# compares only a16 routes (route_tune also times ggml's matrix kernel, int8, under an a16 key).
INT8_FAMILIES = ("ggml_mmq", "ggml_vec", "r8.", "w4a8", "i8.")
FP4_FAMILIES = ("w4a4",)
ROUTES_SHOWN = 10  # the worst cases a routes run lists


def route_class(route):
    return "a8" if route.startswith(INT8_FAMILIES) else "a4" if route.startswith(FP4_FAMILIES) else "a16"


def judge_routes(run, out, tolerance):
    """A route sweep (measure.route_sweep): the route the production path selects at each problem
    and width against every route timed there, in every pass. RT1 at least two complete passes;
    RT2 every pass selected the same routes; RT3 a case counts where the selected and the fastest
    route each reproduce within REPEAT_MEDIANS across the passes, and no slowdown or thermal event
    fell in a pass's tune. A case whose selected route is more than `tolerance` slower than the
    fastest contradicts the route selection there: a route table candidate for this chip."""
    for i, p in enumerate(run.get("passes") or []):
        if p.get("error"):
            out["notes"].append(f"pass {i + 1}: {p['error']}")
    passes = [p for p in run.get("passes") or [] if not p.get("error") and p.get("rows")]
    # A row the tuner did not write (a short row, a time not a positive number) is left out,
    # counted: a submitted file is held to its shape, never trusted to it.
    malformed, kept = 0, []
    for p in passes:
        rows = []
        for r in p.get("rows") or []:
            try:
                if len(r) >= 8 and float(r[7]) > 0:
                    rows.append(r)
                    continue
            except (TypeError, ValueError):
                pass
            malformed += 1
        selected = [r for r in p.get("selected") or [] if isinstance(r, list) and len(r) >= 8]
        kept.append(dict(p, rows=rows, selected=selected))
    passes = kept
    if malformed:
        out["notes"].append(f"{malformed} malformed timing row(s) left out")
    clean = []
    for i, p in enumerate(passes):
        tel = p.get("telemetry") or {}
        found = reasons_in(tel, window_indices(tel, "route-tune")) if tel else None
        bad = sorted((found or set()) & set(ROUTE_REJECT_REASONS))
        if bad:
            out["notes"].append(f"a pass rejected: RT3 {','.join(bad)} during its tune")
            continue
        if found and "sw_thermal_slowdown" in found:
            out["notes"].append("a pass's tune under sw_thermal_slowdown (kept: the passes are held "
                                "to each other)")
        if found is None:
            out["notes"].append("a pass's slowdown reasons unknown (kept)")
        # Another compute process on the card can slow some kernels more than others, the same in
        # both passes: RT2/RT3 would not see it. The R2 gate of the other runs.
        apps = p.get("processes_after") or {}
        if apps.get("informative") and apps.get("others"):
            out["notes"].append(f"a pass rejected: RT1 {apps['others']} other compute process(es) "
                                "on the card")
            continue
        clean.append(p)
    row = {"metric": "routes"}
    out["metrics"].append(row)
    if len(clean) < 2:
        row["status"] = "rejected: RT1 fewer than 2 complete passes"
        return
    selections = [{tuple(r[:6]): r[7] for r in p.get("selected") or []} for p in clean]
    if any(s != selections[0] for s in selections[1:]):
        row["status"] = "rejected: RT2 the passes selected different routes"
        return
    times = {}
    for p in clean:
        seen = set()
        for r in p["rows"]:
            key = (tuple(r[:6]), r[6])
            if key not in seen:  # one timing a (problem, T, route) a pass
                seen.add(key)
                times.setdefault(key, []).append(float(r[7]))
    by_case = {}
    for (case, route), values in times.items():
        if len(values) == len(clean):
            by_case.setdefault(case, {})[route] = values
    regrets, unstable, worst, untimed = [], 0, [], 0
    for case, selected in selections[0].items():
        routes = {r: v for r, v in (by_case.get(case) or {}).items()
                  if case[1] != "a16" or route_class(r) == "a16"}
        if selected not in routes or len(routes) < 2:
            untimed += 1
            continue
        median = {r: statistics.median(v) for r, v in routes.items()}
        best = min(median, key=median.get)
        spread = lambda v: (max(v) - min(v)) / min(v)  # noqa: E731
        if spread(routes[selected]) > REPEAT_MEDIANS or spread(routes[best]) > REPEAT_MEDIANS:
            unstable += 1
            continue
        regret = median[selected] / median[best]
        regrets.append(regret)
        if regret - 1 > tolerance:
            worst.append((regret, case, selected, best, median[selected], median[best]))
    if not regrets:
        row["status"] = "rejected: RT3 no case reproduced across the passes"
        return
    geomean = statistics.geometric_mean(regrets)
    row.update({"status": "accepted", "measured": round(geomean, 3), "cases": len(regrets)})
    row["notes"] = [f"{len(regrets)} cases (problem x width), {unstable} left out as not reproduced, "
                    f"{untimed} with the selected route untimed or alone; "
                    f"the selected route's time over the fastest: geomean x{geomean:.3f}, "
                    f"worst x{max(regrets):.2f}"]
    for regret, case, selected, best, ts, tb in sorted(worst, reverse=True)[:ROUTES_SHOWN]:
        fmt, compute, epilogue, n, k, t = case
        row["notes"].append(f"{fmt} {compute} {epilogue} {n}x{k} T={t}: selected {selected} "
                            f"{ts:.1f} us, fastest {best} {tb:.1f} us (x{regret:.2f})")
    # route-tune times the routes and does not check their results: a faster route is a table
    # candidate only once the route correctness tests pass on a lab card of this chip.
    row["qualified"] = False
    row["verdict"] = (f"contradicts the route selection on {len(worst)} of {len(regrets)} cases "
                      f"(the selected route over {tolerance * 100:.0f} % slower than one timed in "
                      "every pass): timings only, a route table candidate for this chip once a "
                      "maintainer qualifies the faster routes on a card of it "
                      "(ninferno_linear_generic_test, ninferno_route_classes_test)"
                      if worst else "confirms the route selection (no case over "
                      f"{tolerance * 100:.0f} %)")


def schema_minor(schema):
    """The minor of a `ninferno-user-run/1.N` schema, None for any other spelling (1.04 too)."""
    m = re.fullmatch(re.escape(SCHEMA_MAJOR) + r"\.(0|[1-9]\d{0,2})", str(schema))
    return int(m.group(1)) if m else None


def unknown_keys(doc):
    """The keys of the file, its kit and ninferno blocks and its runs that measure.py does not
    write (a run of an unknown mode is one unknown key: its mode)."""
    out = sorted(set(doc) - TOP_KEYS)
    for name, known in (("kit", KIT_KEYS), ("ninferno", NINFERNO_KEYS)):
        block = doc.get(name)
        if isinstance(block, dict):
            out += [f"{name}.{k}" for k in sorted(set(block) - known)]
    for i, run in enumerate(doc.get("runs") or []):
        if not isinstance(run, dict):
            continue
        mode = run.get("mode")
        if mode not in MODE_KEYS:
            out.append(f"runs[{i}].mode {str(mode)[:40]!r}")
            continue
        out += [f"runs[{i}].{k}" for k in sorted(set(run) - RUN_KEYS - MODE_KEYS[mode])]
    return out


def load_releases(path=RELEASES):
    """The release manifest the build's identity is held to: [{version, commit, engines:
    {platform: {tag: sha256}}}]. A manifest of another shape stops the validator (it is ours, not
    a submission's)."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or doc.get("schema") != RELEASES_SCHEMA or not isinstance(doc.get("releases"), list):
        raise ValueError(f"{path}: not a {RELEASES_SCHEMA} manifest")
    for r in doc["releases"]:
        engines = r.get("engines") if isinstance(r, dict) else None
        if (not isinstance(r.get("version"), str) or not re.fullmatch(r"[0-9a-f]{40}", str(r.get("commit")))
                or not isinstance(engines, dict) or not all(
                    isinstance(e, dict) and all(re.fullmatch(r"[0-9a-f]{64}", str(s)) for s in e.values())
                    for e in engines.values())):
            raise ValueError(f"{path}: a release without its version, commit or engines' SHA-256")
    return doc["releases"]


def provenance(doc, releases):
    """P1: the build that measured is a release's. Its version, its commit and the SHA-256 of the
    engine that ran (the executable holding this card's kernels) must all be one release's entry
    in the release manifest; None when they are, else why not."""
    nf = doc.get("ninferno") if isinstance(doc.get("ninferno"), dict) else {}
    build = nf.get("build") if isinstance(nf.get("build"), dict) else {}
    engine = nf.get("engine") if isinstance(nf.get("engine"), dict) else {}
    version, commit = build.get("version"), build.get("git_commit")
    tag, sha = engine.get("tag"), engine.get("sha256")
    if not all(isinstance(x, str) and x for x in (version, commit, tag, sha)):
        return "P1 no build identity (the build's version and commit, the engine's SHA-256: kit schema 1.4)"
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return f"P1 the build's commit {commit[:48]!r} is no release's (a local or modified build)"
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        return "P1 the engine's SHA-256 is malformed"
    entry = next((r for r in releases if r.get("version") == version), None)
    if entry is None:
        return f"P1 version {version[:32]!r} is not in the release manifest"
    if entry["commit"] != commit:
        return f"P1 the build's commit is not release {version}'s"
    if not any(engines.get(tag) == sha for engines in entry["engines"].values()):
        return f"P1 the sm_{tag[:8]} engine's SHA-256 is not release {version}'s (a rebuilt or modified engine)"
    return None


def file_rules(doc, releases):
    """R0 and P1, before any run is read: (rejected or None)."""
    if not isinstance(doc, dict):
        return "R0 schema: the file is not one JSON object"
    minor = schema_minor(doc.get("schema", ""))
    if minor is None or not isinstance(doc.get("card"), dict) or not isinstance(doc.get("runs"), list) \
            or not all(isinstance(r, dict) for r in doc["runs"]):
        return "R0 schema"
    if minor not in SCHEMA_MINORS:
        return f"R0 schema: minor {minor} is newer than this validator knows ({SCHEMA_MAJOR}.{max(SCHEMA_MINORS)})"
    keys = unknown_keys(doc)
    if keys:
        return "R0 unknown keys: " + ", ".join(k[:60] for k in keys[:10])
    if releases is not None:
        return provenance(doc, releases)
    return None


def judge_plain(doc, run, out, capped, tolerance):
    """R1-R7 for a plain start's run (and a switch configuration's: the same start, its KV and
    activations pinned)."""
    plan = run.get("plan") or {}
    passes = run.get("passes") or []
    # R1: every start ran what the plan priced (its storages, as the start's `choice |` line
    # says them) and the same decisions (one fingerprint across the passes).
    chosen = plan.get("chosen") or {}
    mismatch, identity_unknown = None, False
    for p in passes:
        if p.get("error"):
            continue
        served = p.get("served") or {}
        line = served.get("choice") or ""
        # A start that does not say what it chose cannot be held to the plan: no verdict.
        if not line or not served.get("fingerprint"):
            identity_unknown = True
        for key, word in (("kv", "KV"), ("activations", "activations")):
            if line and chosen.get(key) and f"{word} {chosen[key]}" not in line:
                mismatch = f"R1 the start chose '{line.split('|')[0].strip()}', the plan {key} {chosen[key]}"
    prints = {(p.get("served") or {}).get("fingerprint") for p in passes if not p.get("error")}
    prints.discard(None)
    if len(prints) > 1:
        mismatch = "R1 the passes started with different decision fingerprints"
    if identity_unknown:
        out["notes"].append("R1 unknown: a start did not report its choice or fingerprint")
    if mismatch:
        out["notes"].append(mismatch)
        return
    kept = []
    for i, p in enumerate(passes):
        rule, notes, per_metric = pass_rules(p)
        out["notes"] += [f"pass {i + 1}: {n}" for n in notes]
        if rule:
            out["notes"].append(f"pass {i + 1} rejected: {rule}")
            continue
        kept.append((p, per_metric))
    predicted = {"decode": chosen.get("decode_tok_s_at_depth"), "prefill": chosen.get("prefill_tok_s")}
    depth = chosen.get("depth")
    # The lengths the plan priced: decode at the choice's depth, prefill at its typical prompt.
    at = {"decode": depth, "prefill": plan.get("prompt")}
    for metric in ("decode", "prefill"):
        row = {"metric": metric, "predicted": predicted[metric]}
        out["metrics"].append(row)
        usable, unknown = [], False
        for p, per_metric in kept:
            found = per_metric.get(metric)
            unknown = unknown or found is None
            found = found or set()
            bad = sorted(found & set(REJECT_REASONS))
            if bad:
                row.setdefault("notes", []).append("a pass rejected: R3 " + ",".join(bad))
                continue
            if found & set(RECORD_REASONS):
                row.setdefault("notes", []).append("power cap events (recorded, stock behaviour)")
            usable.append(p)
        clock, power = window_load(usable, metric)
        if clock is not None:
            row["sm_clock_mhz"] = clock
        if power is not None:
            row["power_w"] = power
        medians = [metric_values(p, metric)[0] for p in usable]
        medians = [m for m in medians if isinstance(m, (int, float)) and m > 0]
        if len(medians) < 2:
            row["status"] = "rejected: R6 fewer than 2 usable passes"
            continue
        spreads, no_spread = [], False
        for p in usable:
            med, lo, hi, _ = metric_values(p, metric)
            if all(isinstance(x, (int, float)) for x in (med, lo, hi)) and med > 0:
                spreads.append((hi - lo) / med)
            else:
                no_spread = True
        apart = (max(medians) - min(medians)) / min(medians)
        if no_spread:
            row["status"] = "rejected: R5 a pass without its min..max"
            continue
        if apart > REPEAT_MEDIANS:
            row["status"] = f"rejected: R5 passes {apart * 100:.1f} % apart"
            continue
        if spreads and max(spreads) > REPEAT_SPREAD:
            row["status"] = f"rejected: R5 a pass spans {max(spreads) * 100:.1f} % of its median"
            continue
        want = at[metric]
        # Every contributing pass at the length the plan priced (each request's range).
        off = None
        for p in usable:
            m = (p.get("measured") or {}).get(metric) or {}
            span = m.get("prompt_tokens_range") or [m.get("prompt_tokens")] * 2
            if not want or not all(isinstance(x, (int, float)) for x in span):
                off = "no token count"
                break
            worst = max(abs(x - want) for x in span)
            if worst / want > DEPTH_MATCH:
                off = f"a request at {span[0] if abs(span[0] - want) == worst else span[1]:.0f} tokens"
                break
        if off:
            row["status"] = f"rejected: R7 {off}, the plan priced {want}"
            continue
        measured = statistics.median(medians)
        row["measured"] = round(measured, 2)
        row["status"] = "accepted"
        if not isinstance(row["predicted"], (int, float)) or row["predicted"] <= 0:
            continue
        ratio = measured / row["predicted"]
        row["ratio"] = round(ratio, 3)
        entry = (f"the speed model's estimate for this {doc['card'].get('smi', {}).get('name')}"
                 f" ({run.get('repo')} {run.get('quant')}, {metric}, C=1, "
                 f"{'depth' if metric == 'decode' else 'prompt'} {want})")
        if chosen.get("speed_transferred"):
            entry += ", transferred from another card: tests the transfer rule"
        if capped:
            row["verdict"] = "not used: the card is capped"
        elif unknown:
            row["verdict"] = "not used: R3 unknown (no clock event reasons in a window)"
        elif power_unknown(doc):
            row["verdict"] = "not used: the power source (AC or battery) is unknown"
        elif identity_unknown:
            row["verdict"] = "not used: R1 unknown (a start did not report its choice)"
        elif abs(ratio - 1) <= tolerance:
            row["verdict"] = "confirms " + entry
        else:
            row["verdict"] = "contradicts " + entry


# --- Switch factors (W1) and KLD terms (K1-K2): the design note's tables; change them there first.

# The base a switch configuration's speed is held to: INT8 KV under the fast route, the codec the
# KV read factors are measured against (choice_constants.h kKvReadFactor, kExactComputeEta).
SWITCH_BASE = ("int8", "fast")
# Two lab cards' KLD terms of one switch differ by up to 13 % (the KV codecs of Qwen3.5-9B, RTX 5070
# Ti and RTX 4070 Ti); a user's term within this of the lab's is reported as confirming the term
# (K2). A reporting word only: no term changes from it.
KLD_TOLERANCE = 0.15
# The reference every term is measured against (configuration-choice.md: the exact route, BF16 KV,
# FP32 state), at ninferno-perplexity's context and stride.
KLD_REFERENCE = {"activations": "exact", "kv": "bf16", "state": "f32", "context": 4096, "stride": 2048}
# The corpus the lab's terms are on: its manifest's corpus_id, as ninferno-perplexity reports it
# (report.json corpus.id), in --quick mode (corpus.mode).
KLD_MANIFEST = HERE.parents[1] / "eval/corpora/perplexity-1m/manifest.json"


def kld_corpus():
    """`<corpus_id>/quick` of the lab's corpus, None when its manifest is not beside the validator."""
    corpus_id = (load_json(KLD_MANIFEST) or {}).get("corpus_id")
    return f"{corpus_id}/quick" if isinstance(corpus_id, str) and corpus_id else None


def judge_switch_factors(doc, runs, reports, tolerance):
    """W1: a switch configuration's decode against the base's on the same card, measured against
    the plan's own ratio. A card's absolute error cancels in the ratio, which is what the worth
    compares between two candidates on one card: it tests the generation's KV read factor of the
    codec (the exact route's compute factor for exact activations). One report per model."""
    by_model = {}
    for run, rep in zip(runs, reports):
        if run.get("mode") == "switch" and not run.get("error"):
            by_model.setdefault((run.get("repo"), run.get("quant")), []).append((run, rep))
    out = []
    for (repo, quant), pairs in by_model.items():
        summary = {"id": f"{repo} {quant}", "mode": "switch factors", "metrics": [], "notes": []}
        out.append(summary)

        def decode(rep):
            return next((m for m in rep["metrics"] if m["metric"] == "decode"), {})
        base = next(((r, rep) for r, rep in pairs if (r.get("kv"), r.get("activations")) == SWITCH_BASE), None)
        if base is None:
            summary["notes"].append("W1 no base configuration (KV int8, fast) measured: no ratio")
            continue
        b = decode(base[1])
        for run, rep in pairs:
            if run is base[0]:
                continue
            kv, act = run.get("kv"), run.get("activations")
            row = {"metric": f"KV {kv}, activations {act} over KV int8, fast"}
            summary["metrics"].append(row)
            d = decode(rep)
            if b.get("status") != "accepted" or d.get("status") != "accepted":
                row["status"] = "rejected: W1 the configuration's or the base's decode was not accepted"
                continue
            if not all(isinstance(x.get("predicted"), (int, float)) and x["predicted"] > 0 for x in (b, d)):
                row["status"] = "accepted"
                row["verdict"] = "no prediction: the plan priced one of the two configurations not"
                continue
            row["status"] = "accepted"
            row["predicted"] = round(d["predicted"] / b["predicted"], 3)
            row["measured"] = round(d["measured"] / b["measured"], 3)
            ratio = row["measured"] / row["predicted"]
            row["ratio"] = round(ratio, 3)
            gate = next((x["verdict"] for x in (b, d) if str(x.get("verdict", "")).startswith("not used")), None)
            what = ("the exact route's compute factor" if act == "exact"
                    else f"the KV read factor of {kv}")
            entry = (f"{what} on this {doc['card'].get('smi', {}).get('name')}'s generation ({repo} {quant}, "
                     f"decode at depth {(run.get('plan') or {}).get('chosen', {}).get('depth')})")
            if gate:
                row["verdict"] = gate
            elif abs(ratio - 1) <= tolerance:
                row["verdict"] = "confirms " + entry
            else:
                row["verdict"] = "contradicts " + entry
    return out


def judge_kld(run, out):
    """K1-K2 for a KLD run: each switch's KL divergence from the exact reference on the lab's
    corpus, against the plan's term for that switch. A model constant: no card rule applies."""
    ref = run.get("reference") or {}
    if any(ref.get(k) != v for k, v in KLD_REFERENCE.items()):
        out["metrics"].append({"metric": "kld", "status": "rejected: K1 the reference is not the exact "
                               "route with BF16 KV and an FP32 state at context 4096, stride 2048"})
        return
    corpus = kld_corpus()
    if corpus is None or ref.get("corpus") != corpus:
        out["metrics"].append({"metric": "kld", "status": f"rejected: K1 the corpus is not the lab's ({corpus})"})
        return
    for term in run.get("terms") or []:
        if not isinstance(term, dict):
            continue
        row = {"metric": f"kld {term.get('axis')} {term.get('value')}"}
        out["metrics"].append(row)
        kld, top1 = term.get("kld"), term.get("top1")
        if term.get("error"):
            row["status"] = "rejected: K1 " + str(term["error"])[:200]
            continue
        if not isinstance(kld, (int, float)) or isinstance(kld, bool) or not 0 <= kld < 10 \
                or not isinstance(top1, (int, float)) or not 0 <= top1 <= 1:
            row["status"] = "rejected: K1 no KLD and top-1 agreement in range"
            continue
        row.update({"status": "accepted", "measured": round(kld, 5)})
        worst = (term.get("worst_token") or {}).get("nats") if isinstance(term.get("worst_token"), dict) else None
        if isinstance(worst, (int, float)) and not isinstance(worst, bool) and worst >= 0:
            row["worst_token"] = round(worst, 3)
            if worst > WORST_TOKEN_NATS:
                row["note"] = (f"a token {worst:.1f} nats under the exact reference's best: look at the text "
                               "there (does the exact answer make sense on it?) before the engine is blamed")
        if term.get("axis") == "pair":
            row["verdict"] = "the pair a start takes; no plan term prices the two together"
            continue
        lab = term.get("plan") if isinstance(term.get("plan"), dict) else {}
        entry = f"the {term.get('axis')} {term.get('value')} term of {run.get('repo')} {run.get('quant')}"
        candidate = ("no lab term: " + entry + " is a candidate model constant (proxy evidence until "
                     "a maintainer reproduces it on a lab card)")
        if not lab.get("measured") or not isinstance(lab.get("kld"), (int, float)) or lab["kld"] <= 0:
            row["verdict"] = candidate
            continue
        row["predicted"] = lab["kld"]
        ratio = kld / lab["kld"]
        row["ratio"] = round(ratio, 3)
        if lab.get("transferred"):
            # The plan borrows another family's term for the estimate it shows: the ratio says how
            # far the borrowing is off, and the user's value is this family's candidate.
            row["verdict"] = candidate + "; the plan borrows another family's term"
            continue
        row["verdict"] = ("confirms " if abs(ratio - 1) <= KLD_TOLERANCE else "contradicts ") + entry


def validate(doc, tolerance=TOLERANCE, registry=None, releases=None):
    """The report of `doc`; `registry` the drafter registry its spec runs are held to (the
    in-tree one when None); `releases` the release manifest the build is held to (P1; None: not
    checked, for the kit's own report on the user's machine and a lab's own build)."""
    report = {"schema": doc.get("schema") if isinstance(doc, dict) else None, "file": "accepted",
              "capped": [], "runs": []}
    rejected = file_rules(doc, releases)
    if rejected:
        report["file"] = "rejected: " + rejected
        return report
    rejected, capped = card_rules(doc)
    if rejected:
        report["file"] = "rejected: " + rejected
        return report
    report["capped"] = capped
    report["unknown"] = card_unknowns(doc["card"].get("smi") or {})
    reference = None
    for run in doc["runs"]:
        out = {"id": run.get("id"), "mode": run.get("mode"), "metrics": [], "notes": []}
        report["runs"].append(out)
        if run.get("error"):
            out["notes"].append("R6 " + str(run["error"]))
            if run.get("mode") == "spec":
                out["candidate"] = "no: the run failed"
            continue
        if run.get("fetch_beside"):
            out["notes"].append("R8 measured while the kit fetched a model (the host converting it): "
                                "a host-bound time here may be low")
        if run.get("mode") == "spec":
            registry = registry if registry is not None else (load_json(REGISTRY) or {})
            judge_spec(doc, run, out, capped, registry, tolerance)
        elif run.get("mode") == "hard50":
            reference = reference if reference is not None else (load_json(HARD_REFERENCE) or {})
            judge_hard50(run, out, reference)
        elif run.get("mode") == "routes":
            judge_routes(run, out, tolerance)
        elif run.get("mode") == "kld":
            judge_kld(run, out)
        else:  # plain, switch
            if run.get("mode") == "switch":
                out["id"] = f"{run.get('id')} KV {run.get('kv')}, activations {run.get('activations')}"
            judge_plain(doc, run, out, capped, tolerance)
    report["runs"] += judge_switch_factors(doc, doc["runs"], report["runs"], tolerance)
    return report


class Refused(ValueError):
    """A file the validator does not parse (R0): its size, its encoding or its JSON."""


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise Refused("R0 a key given twice in one object")
    return dict(pairs)


def _no_constant(name):
    raise Refused(f"R0 {name} is not JSON")


def _finite(text):
    """A JSON number as a float, refused when it is not finite: json reads 1e400 as inf without
    calling parse_constant."""
    value = float(text)
    if not math.isfinite(value):
        raise Refused(f"R0 the number {text[:24]} is not finite")
    return value


def load_run(path, max_bytes=None):
    """The file at `path` as JSON, nothing else: a regular file (no link) of at most `max_bytes`
    (MAX_FILE_BYTES), UTF-8, one JSON value without NaN or Infinity and without a key given twice.
    Refused (R0) otherwise; nothing of it is executed or imported."""
    max_bytes = MAX_FILE_BYTES if max_bytes is None else max_bytes
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise Refused("R0 not a regular file")
    if p.stat().st_size > max_bytes:
        raise Refused(f"R0 the file is over the size cap ({p.stat().st_size} > {max_bytes} bytes)")
    with open(p, "rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise Refused(f"R0 the file is over the size cap ({max_bytes} bytes)")
    try:
        text = data.decode("utf-8")
        return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant,
                          parse_float=_finite)
    except UnicodeDecodeError:
        raise Refused("R0 not UTF-8") from None
    except RecursionError:
        raise Refused("R0 nested too deep") from None
    except json.JSONDecodeError as e:
        raise Refused(f"R0 not JSON ({e.msg}, line {e.lineno})") from None


def render(report):
    lines = [f"schema {report['schema']}: {report['file']}"]
    if report["capped"]:
        lines.append("capped (kept for the record, not used to confirm): " + "; ".join(report["capped"]))
    if report.get("unknown"):
        lines.append("R4 could not check: " + "; ".join(report["unknown"]))
    for run in report["runs"]:
        lines.append(f"- {run['id']} ({run['mode']})")
        for note in run["notes"]:
            lines.append(f"    note: {note}")
        if run.get("candidate"):
            lines.append(f"    registry candidate: {run['candidate']}")
        for m in run["metrics"]:
            text = f"    {m['metric']}: {m['status']}"
            if "measured" in m:
                text += (f"; predicted {m['predicted']}, measured {m['measured']}"
                         if m.get("predicted") is not None else f"; measured {m['measured']}")
            if "ratio" in m:
                text += f" (x{m['ratio']})"
            load = [f"{m['sm_clock_mhz']} MHz" if m.get("sm_clock_mhz") else None,
                    f"{m['power_w']} W" if m.get("power_w") else None]
            if any(load):
                text += " at " + ", ".join(x for x in load if x)
            lines.append(text)
            if m.get("verdict"):
                lines.append(f"      {m['verdict']}")
            for note in m.get("notes", []):
                lines.append(f"      note: {note}")
    return "\n".join(one_line(line) for line in lines)


def one_line(text):
    """`text` with every control character escaped (a newline as \\n): a submitted string (an id,
    an error, the schema) never starts a line of its own, so it cannot be read as a CI runner's
    command (::error::, ::add-mask::, ...)."""
    return re.sub(r"[\x00-\x1f\x7f  \x85]", lambda m: repr(m.group())[1:-1], str(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("runs", nargs="+", metavar="RUN.json", help="ninferno-user-run JSON files")
    ap.add_argument("--json", action="store_true", help="print the reports as JSON")
    ap.add_argument("--tolerance", type=float, default=TOLERANCE)
    ap.add_argument("--releases", default=str(RELEASES), help="the release manifest (P1)")
    ap.add_argument("--any-build", action="store_true",
                    help="skip P1: a lab's own build, never a submission")
    args = ap.parse_args()
    releases = None if args.any_build else load_releases(args.releases)
    failed, reports = 0, {}
    for path in args.runs:
        try:
            report = validate(load_run(path), args.tolerance, releases=releases)
        except Refused as e:
            report = {"schema": None, "file": f"rejected: {e}", "capped": [], "runs": []}
        except (AttributeError, TypeError, KeyError, IndexError, ValueError, ZeroDivisionError,
                OverflowError) as e:
            # A value of another type or size than measure.py writes, somewhere the rules read it:
            # this file is rejected, the next ones are still read.
            report = {"schema": None, "file": f"rejected: R0 a malformed value ({type(e).__name__})",
                      "capped": [], "runs": []}
        failed += report["file"].startswith("rejected")
        reports[os.path.basename(path)] = report
        if not args.json:
            print((f"== {one_line(os.path.basename(path))}\n" if len(args.runs) > 1 else "") + render(report))
    if args.json:
        print(json.dumps(reports if len(args.runs) > 1 else reports.popitem()[1], indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
