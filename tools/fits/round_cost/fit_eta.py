"""A speculation round's cost from facts (src/spec/round_cost.h) against the lab's measurements.

    python fit_eta.py [--hard DIR]

Reads the shipped registry's pairs (their round_facts and lab_board, tools/spec/round_facts.py) and
the PCI-ID table (src/core/data/gpu_facts.json). Prints:
  1. eta per generation (round_cost.h kSmallTEta): the share of the int8 tensor peak that makes
     R(facts) fit the measured rounds of Qwen targets (qwen3_5, not Q8_0) verifying 5-8 rows
     (k 4..7), least squares on log(R measured / R facts);
  2. R(facts) against R measured (a round's seconds over plain decode's seconds a token, the mean
     over the sections) per card, family and depth class;
  3. per generation of two lab cards or more, each card's rounds against R(facts) at the eta
     fitted on the generation's other cards only (a hold-out of the card), and the configuration
     (k <= 7) a plan picks for a target the other card measured: the other card's tokens a round
     over this card's R(facts), each section weighted as the mix (section_weight), against the
     configuration this card's own tune measured fastest (k <= 7);
  4. with --hard DIR (hard50 results: DIR/<board>/<tag>/{plain,mtp:K,dflash:K}.json, <board> a PCI
     device id such as 0x2782, or a name --hard-ids maps to one), the speedup
     E / R(facts) on each card with that card left out of its generation's eta fit, against the
     measured speedup (E counted as tokens - 1 - accepted - plain steps rounds).
A card is its chip and SM count ("ad104:60sm"): boards with other ids or names but the same chip and
SM count are grouped as one card, and where a run was measured does not name it. Each row still uses
its own board's memory rate, bus width and boost clock.
A generation with one card has no hold-out; --hard prints a note on stderr for each directory it skips.
"""
import argparse
import collections
import glob
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REG = json.loads((ROOT / "src/spec/data/drafter_registry.json").read_text(encoding="utf-8"))
BOARDS = {g["id"].upper(): g for g in json.loads((ROOT / "src/core/data/gpu_facts.json").read_text(encoding="utf-8"))["gpus"]}
GEN = {70: "volta", 75: "turing", 86: "ga10x", 89: "ada", 120: "gb20x"}
SHARE = 0.30
HARD_TAGS = {"q9b_q4km": "unsloth/Qwen3.5-9B-MTP-GGUF@9716a636ee4bddc3fed678220b7a33dd2a4160ae Q4_K_M",
             "g12_q4km": "unsloth/gemma-4-12b-it-GGUF@fc034cfff751157913579611efad8462ac1be606 Q4_K_M",
             "oss20": "ggml-org/gpt-oss-20b-GGUF@15dcfc7e7c608c6161507211ed43c5b590801b4b MXFP4",
             "oss20_m": "ggml-org/gpt-oss-20b-GGUF@15dcfc7e7c608c6161507211ed43c5b590801b4b MXFP4",
             "q36_q4km": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF@5bc3e238d916f48a861bac2f8a1990a0e9b7e98d UD-IQ3_S"}


def board(pci):
    r = BOARDS[pci.upper()]
    s8 = 512 if r["cc"] == 70 else 2048  # core/generation.h s8; Volta dp4a's 512
    # Boards are grouped by chip and SM count (the registry's own tune key), never by a name, a PCI
    # id or where a run was measured: two measurements of one chip are one card. The grouping only
    # decides what is held out; bw and peak below are this board's own rates.
    return dict(name=r["name"], card=f'{r["chip"]}:{r["sms"]}sm', gen=GEN[r["cc"]],
                bw=r["bus_bits"] / 8 * r["gbps"] * 1e9, peak=s8 * r["sms"] * r["boost_mhz"] * 1e6)


def frac(p, rows):
    if not p.get("experts"):
        return 1.0
    pick = p["experts_used"] / p["experts"]
    return pick + SHARE * ((1 - (1 - pick) ** rows) - pick)


def cost(p, rows, kappa):
    act = p["experts_used"] / p["experts"] if p.get("experts") else 1.0
    return (p["bytes"] + p.get("expert_bytes", 0) * frac(p, rows)
            + kappa * 2 * rows * (p["params"] + p.get("expert_params", 0) * act))


def config(c):
    """(mode, k, through the proposal head) of a label: "mtp:3", "mtp:3+head"."""
    label, _, suffix = c.partition("+")
    mode, k = label.split(":")
    return mode, int(k), suffix == "head"


def head_rows(p, mode, through_head):
    """The rows a pair's tune drafted `mode` through: its artifact's proposal rows for a "+head"
    configuration (spec-tune drafts the others with the full head); 0 the full head."""
    return int((p["tune"].get("proposal_rows") or {}).get(mode, 0)) if through_head else 0


def head_over(head, rows):
    """spec/round_cost.cpp head_over_rows: a GGUF head's rows in its own format, a checkpoint's
    re-encoded Q4_G64_FP16 (4.25 bits a value)."""
    groups = [g for g in head.get("linears", []) if g["head"]]
    allr = sum(g["n"] for g in groups)
    if not rows or not allr or rows >= allr:
        return head
    share = rows / allr
    params = head["params"] * share
    gguf = all(g["format"].startswith("gguf:") for g in groups)
    return {"bytes": head["bytes"] * share if gguf else params * 4.25 / 8, "params": params}


def R(rf, mode, k, kappa, rows=0):
    d = rf["drafters"].get(mode)
    if d is None:
        return None
    n = k if d["per_draft"] else 1
    # The head apart: MTP's per draft over its rows, DFlash's once over the k drafts; a proposal
    # head over `rows` of its rows.
    head = 0.0
    if "head" in d:
        h = head_over(d["head"], rows)
        head = n * cost(h, d["rows"], kappa) if d["per_draft"] else cost(h, k, kappa)
    return (cost(rf["target"], k + 1, kappa) + n * cost(d, d["rows"], kappa) + head) / cost(rf["target"], 1, kappa)


def measured(pair):
    plain = collections.defaultdict(lambda: [0.0, 0.0])
    rr = collections.defaultdict(lambda: [0.0, 0.0])
    for m in pair["tune"]["measurements"]:
        if m["config"] == "plain":
            plain[m["family"]][0] += m["seconds"]; plain[m["family"]][1] += m["tokens"]
        elif m["rounds"]:
            a = rr[(m["config"], m["family"])]; a[0] += m["seconds"]; a[1] += m["rounds"]
    out = collections.defaultdict(list)
    for (c, f), (s, r) in rr.items():
        if f in plain and plain[f][0] > 0:
            out[c].append((s / r) / (plain[f][0] / plain[f][1]))
    return {c: sum(v) / len(v) for c, v in out.items()}


def family(p):
    # Qwen4 is a family of its own: its verify adds the hyper-connection mixers and QSA, whose
    # small-T shares the Qwen 3.5 rows do not measure (its 12 rounds moved every row 3-13 %).
    k = p["target_repo"]
    return ("gemma" if p["engine"] == "gemma4" else "nemotron" if p["engine"] == "nemotron_h"
            else "gpt-oss" if "oss" in k else "muse" if "Muse" in k
            else "qwen4" if "Qwen4" in k else "qwen")


def rows_of_registry():
    out = []
    for p in REG["pairs"]:
        if "round_facts" not in p or "lab_board" not in p:
            continue
        b = board(p["lab_board"])
        for c, v in measured(p).items():
            mode, k, through = config(c)
            if mode in p["round_facts"]["drafters"]:
                out.append(dict(p=p, gpu=p["tune"]["key"]["gpu"], board=b, mode=mode, k=k, meas=v,
                                rows=head_rows(p, mode, through),
                                fam=family(p), q8="Q8_0" in p["target_repo"],
                                moe=bool(p["round_facts"]["target"].get("experts"))))
    return out


def kappa(b, eta):
    return b["bw"] / (eta * b["peak"])


def fit(rows):
    best = None
    for i in range(400):
        eta = 0.05 * 1.01 ** i
        s = sum(math.log(r["meas"] / R(r["p"]["round_facts"], r["mode"], r["k"], kappa(r["board"], eta), r["rows"])) ** 2
                for r in rows)
        if best is None or s < best[0]:
            best = (s, eta)
    return best[1]


WEIGHT = {"code": 7, "math": 4, "prose": 8, "thinking": 1}  # spec/profile.h section_weight


def sections(pair):
    """{config: {family: (seconds a token, tokens a round)}} of a pair's tune."""
    sums = collections.defaultdict(lambda: [0.0, 0, 0])  # seconds, tokens, rounds
    for m in pair["tune"]["measurements"]:
        a = sums[(m["config"], m["family"])]
        a[0] += m["seconds"]; a[1] += m["tokens"]; a[2] += m["rounds"]
    out = collections.defaultdict(dict)
    for (c, f), (s, t, r) in sums.items():
        if t:
            out[c][f] = (s / t, t / r if r else 1.0)
    return out


def mix_speedup(spt, plain):
    """The mix's speedup from seconds a token by section (plain's sections the reference)."""
    fams = [f for f in plain if f in spt and WEIGHT.get(f)]
    return sum(WEIGHT[f] * plain[f] for f in fams) / sum(WEIGHT[f] * spt[f] for f in fams) if fams else 0.0


def cross(rows):
    """Item 3: a hold-out of each card of a generation with two lab cards or more."""
    print("\n| generation | held-out card | eta (others) | rounds k<=7 | R measured / R facts | rms |"
          "\n|---|---|---|---|---|---|")
    plans = []
    for g in sorted({r["board"]["gen"] for r in rows}):
        cards = sorted({r["board"]["card"] for r in rows if r["board"]["gen"] == g and fitted(r)})
        if len(cards) < 2:
            continue
        for card in cards:
            eta = fit([r for r in rows if r["board"]["gen"] == g and fitted(r) and r["board"]["card"] != card])
            own = [r for r in rows if r["board"]["card"] == card and r["fam"] == "qwen" and not r["q8"] and r["k"] <= 7]
            e = [r["meas"] / R(r["p"]["round_facts"], r["mode"], r["k"], kappa(r["board"], eta), r["rows"]) - 1 for r in own]
            print(f"| {g} | {card} | {eta:.3f} | {len(e)} | {100 * sum(e) / len(e):+.1f} % | {100 * (sum(x * x for x in e) / len(e)) ** .5:.1f} % |")
            # The plan for a target the generation's other card measured, priced for this card.
            for p in REG["pairs"]:
                if "round_facts" not in p or "lab_board" not in p or board(p["lab_board"])["card"] != card:
                    continue
                for q in REG["pairs"]:
                    if (q is p or q.get("target") != p["target"] or "lab_board" not in q
                            or board(q["lab_board"])["gen"] != g or board(q["lab_board"])["card"] == card):
                        continue
                    b = board(p["lab_board"]); own_s = sections(p); other = sections(q)
                    plain = {f: v[0] for f, v in own_s["plain"].items()}
                    best = {}
                    for c in own_s:
                        if c == "plain" or config(c)[1] > 7 or c not in other:
                            continue
                        mode, k, through = config(c)
                        rp = R(p["round_facts"], mode, k, kappa(b, eta), head_rows(p, mode, through))
                        if rp is None:
                            continue
                        # spec/pairs.cpp round_cost_estimate: the other card's measured excess
                        # over its own R(facts) raises the estimate (only up, beyond 5 %), unless
                        # its rounds are a stale engine's (stale_rounds, DECISIONS 118).
                        qb = board(q["lab_board"]); qm = measured(q).get(c)
                        if qm and not stale_rounds(q):
                            excess = qm / R(q["round_facts"], mode, k, kappa(qb, eta),
                                            head_rows(q, mode, through))
                            rp *= excess if excess > 1.05 else 1.0
                        pred = {f: plain[f] * rp / other[c][f][1] for f in plain if f in other[c]}
                        meas = {f: v[0] for f, v in own_s[c].items()}
                        best[c] = (mix_speedup(pred, plain), mix_speedup(meas, plain))
                    if best:
                        pc = max(best, key=lambda c: best[c][0]); mc = max(best, key=lambda c: best[c][1])
                        plans.append((card, p["target_repo"].split("@")[0] + " " + p["target_repo"].split(" ")[-1],
                                      board(q["lab_board"])["card"], pc, best[pc][0], best[pc][1], mc, best[mc][1]))
    print("\n| card | target | E from | plan picks | predicted x | measured x of it | measured best | its x |"
          "\n|---|---|---|---|---|---|---|---|")
    for t in plans:
        print(f"| {t[0]} | {t[1]} | {t[2]} | {t[3]} | {t[4]:.2f} | {t[5]:.2f} | {t[6]} | {t[7]:.2f} |")


def stale_rounds(pair):
    """spec/pairs.cpp stale_rounds: the kernels a round launched fall somewhere as the depth grows
    within one drafter mode and head (a stale engine's rounds, DECISIONS 118)."""
    by = collections.defaultdict(lambda: [0, 0])
    for m in pair["tune"]["measurements"]:
        if m["config"] != "plain" and m.get("graph_kernels", 0) > 0 and m.get("graph_rounds", 0) > 0:
            mode, k, through = config(m["config"])
            a = by[(mode, through, k)]; a[0] += m["graph_kernels"]; a[1] += m["graph_rounds"]
    last = None
    for (mode, through, k), (kern, rounds) in sorted(by.items()):
        if last and last[0] == (mode, through) and kern / rounds < last[1] - 0.5:
            return True
        last = ((mode, through), kern / rounds)
    return False


def fitted(r):
    return r["fam"] == "qwen" and not r["q8"] and 4 <= r["k"] <= 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard")
    ap.add_argument("--hard-ids", help="JSON {directory name: PCI device id} for --hard directories")
    args = ap.parse_args()
    rows = rows_of_registry()
    gens = sorted({r["board"]["gen"] for r in rows})
    etas = {}
    print("| generation | eta | cards |\n|---|---|---|")
    for g in gens:
        sel = [r for r in rows if r["board"]["gen"] == g and fitted(r)]
        etas[g] = fit(sel)
        print(f"| {g} | {etas[g]:.3f} | {', '.join(sorted({r['board']['card'] for r in sel}))} |")
    print("\n| card | family | k | rounds | R measured / R facts: mean | rms |\n|---|---|---|---|---|---|")
    grp = collections.defaultdict(list)
    for r in rows:
        key = (r["board"]["card"], r["fam"] + (" MoE" if r["moe"] else "") + (" Q8_0" if r["q8"] else ""),
               "8-16" if r["k"] > 7 else "1-7")
        grp[key].append(r["meas"] / R(r["p"]["round_facts"], r["mode"], r["k"], kappa(r["board"], etas[r["board"]["gen"]]), r["rows"]) - 1)
    for (card, fam, ks), e in sorted(grp.items()):
        print(f"| {card} | {fam} | {ks} | {len(e)} | {100 * sum(e) / len(e):+.1f} % | {100 * (sum(x * x for x in e) / len(e)) ** .5:.1f} % |")
    cross(rows)
    if args.hard:
        print("\n| held-out card (board) | model | config | E | measured x | predicted x | error |\n|---|---|---|---|---|---|---|")
        pairs = {p["target_repo"]: p for p in REG["pairs"] if "round_facts" in p}
        # A directory names its board by PCI id, or through --hard-ids; the board's facts give the
        # card (chip and SM count), held out of the eta fit with every registry row of that card,
        # whichever id the row or the directory carries.
        ids = json.loads(Path(args.hard_ids).read_text(encoding="utf-8")) if args.hard_ids else {}
        if not isinstance(ids, dict):
            ap.error("--hard-ids must hold a JSON object {directory name: PCI device id}")

        def skip(d, why):
            print(f"fit_eta --hard: skipped {d}: {why}", file=sys.stderr)

        for d in sorted(glob.glob(os.path.join(args.hard, "*", "*"))):
            board_dir, tag = Path(d).parts[-2:]
            key = HARD_TAGS.get(tag)
            pci = ids.get(board_dir, board_dir)
            if not isinstance(pci, str):
                skip(d, f"--hard-ids maps {board_dir!r} to {pci!r}, not a PCI device id string")
                continue
            named = pci
            pci = pci.upper()
            if key not in pairs:
                skip(d, f"tag {tag!r} is not one of the known tags {sorted(HARD_TAGS)}")
                continue
            if pci not in BOARDS:
                skip(d, f"{named!r} is not a PCI device id of src/core/data/gpu_facts.json (name the directory so, or map it with --hard-ids)")
                continue
            if BOARDS[pci]["cc"] not in GEN:
                skip(d, f"compute capability {BOARDS[pci]['cc']} of {named!r} has no generation row in GEN")
                continue
            if not os.path.exists(os.path.join(d, "plain.json")):
                skip(d, "no plain.json")
                continue
            b = board(pci)
            sel = [r for r in rows if r["board"]["gen"] == b["gen"] and fitted(r) and r["board"]["card"] != b["card"]]
            if not sel:
                skip(d, f"generation {b['gen']} has no other card than {b['card']}")
                continue
            eta = fit(sel)
            plain = json.load(open(os.path.join(d, "plain.json")))["summary"]
            for f in sorted(glob.glob(os.path.join(d, "*.json"))):
                c = os.path.basename(f)[:-5].replace("_", ":")
                if c == "plain" or config(c)[1] > 7:
                    continue
                run = json.load(open(f))
                acc = sum(x["accepted"] for x in run["rows"])
                rounds = sum(max(x["tokens"] - 1 - x["accepted"] - x.get("plain_steps", 0), 0) for x in run["rows"])
                mode, k, through = config(c)
                rp = R(pairs[key]["round_facts"], mode, k, kappa(b, eta), head_rows(pairs[key], mode, through))
                if not rounds or rp is None:
                    continue
                E = (acc + rounds) / rounds
                S = run["summary"]["tok_s"] / plain["tok_s"]
                print(f"| {b['card']} {b['name']} | {tag} | {c} | {E:.2f} | {S:.2f} | {E / rp:.2f} | {100 * (E / rp / S - 1):+.0f} % |")


if __name__ == "__main__":
    main()
