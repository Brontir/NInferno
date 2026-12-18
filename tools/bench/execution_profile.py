"""Import one board's raw lab probes for offline route-analyzer --execution.

    python3 tools/bench/execution_profile.py --pci-id ID --inputs runs --output profile.json

The directory holds isa_probe_<arch>.txt, launch_probe_<arch>.txt, warp_inflight_<arch>.txt,
rowprobe_<arch>.txt, latload_<chip>.txt and lineprobe_<chip>.txt. PCI id identifies the registry
row. The raw headers give the product name and SM count, not a PCI product id. Keep the original
run bundle with the report. Nothing is probed, installed or changed in the engine's facts tables.
"""
import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tools.bench.isa_probe import isa_probe as isa
from tools.bench.latload import curves
from tools.bench.rowprobe import ceilings
from tools.bench.warp_inflight import warp_inflight as warp


def positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def board(pci_id):
    registry = json.loads((ROOT / "src/core/data/gpu_facts.json").read_text(encoding="utf-8"))
    for row in registry["gpus"]:
        if int(row["id"], 16) == pci_id:
            return row
    raise ValueError(f"unknown PCI device id {pci_id:#x}")


def pci_address(head):
    addresses = [s.rsplit(" at PCI ", 1)[1] for s in head["notes"] if " is the GPU at PCI " in s]
    if len(addresses) != 1 or not addresses[0]:
        raise ValueError(f"{head['probe']}: need one PCI address")
    return addresses[0]


def check_run(head, gpu, arch, reference):
    if (int(head["cc"]) != gpu["cc"] or int(head["sms"]) != gpu["sms"] or
            head["arch"] != "sm_" + arch or isa.card_label(head["card"]) != isa.card_label(gpu["name"])):
        raise ValueError(f"{head['probe']} does not match {gpu['id']} ({gpu['name']})")
    for key in ("card", "driver", "runtime", "nvcc", "l2_bytes", "mem_clock_khz"):
        if key in head and head[key] != reference.get(key):
            raise ValueError(f"{head['probe']}: {key} differs from ISA run")
    if pci_address(head) != pci_address(reference):
        raise ValueError(f"{head['probe']}: mismatched PCI address")
    if any(n.startswith((isa.WAIVED, warp.CLOCK_WAIVED)) for n in head["notes"]):
        print(f"warning: {head['probe']} recorded a waived probe check", file=sys.stderr)


def row_grid(rows):
    # The complete set printed by rowprobe.cu. A partial maximum can look plausible.
    expected = {(pitch, p, rc, c) for pitch in (2304, 6912, 9216) for p in (32, 64, 128, 256)
                for rc in (16, 32, 64) for c in (1, 2, 4, 8, 16)
                if 1 <= rc * p // 512 <= 32 and rc * p // 512 * c <= 64 and pitch % p == 0}
    for row in rows:
        parts = row.split()
        if len(parts) != 8 or not row[0].isdigit():
            raise ValueError("rowprobe: malformed data")
        key = tuple(map(int, parts[:4]))
        if key not in expected:
            raise ValueError("rowprobe: duplicate or unexpected point")
        expected.remove(key)
        positive(float(parts[6]), "rowprobe time")
        positive(float(parts[7]), "rowprobe bandwidth")
    if expected:
        raise ValueError("rowprobe: incomplete grid")


def visit_grid(rows, sms):
    # visit() normalizes against the fastest full-line measurement. Losing that
    # one point can inflate every share even if each fragment group is complete.
    expected = {("run512", wk, cps, f) for wk in (2, 4, 8, 16, 32)
                for cps in range(1, 7) if wk * cps <= 64 for f in (1, 2, 4, 8)}
    expected.update(("frag32", wk, cps, f) for wk in (4, 8) for cps in (3, 4) for f in (1, 2, 4))
    for row in rows:
        match = curves.LINE_ROW.fullmatch(row.strip())
        if not match or int(match[5]) != sms:
            continue
        key = (match[1], int(match[2]), int(match[3]), int(match[4]))
        if key[0] != "run512" and not (key[0] == "frag32" and key[1] in (4, 8)
                                       and key[2] in (3, 4) and key[3] in (1, 2, 4)):
            continue
        if key not in expected:
            raise ValueError("lineprobe: duplicate or unexpected point")
        expected.remove(key)
        positive(float(match[6]), "lineprobe bandwidth")
        positive(float(match[7]), "lineprobe time")
    if expected:
        raise ValueError("lineprobe: incomplete grid")


def memory_curves(inputs, gpu, arch, card, l2):
    chip, sms = gpu["chip"], gpu["sms"]
    row = inputs / f"rowprobe_{arch}.txt"
    lat = inputs / f"latload_{chip}.txt"
    line = inputs / f"lineprobe_{chip}.txt"
    rows = row.read_text(encoding="utf-8").splitlines()
    if len(rows) < 5 or rows[0].split(",")[0] != card or rows[1] != f"# {card} sms {sms}":
        raise ValueError("rowprobe: inconsistent board")
    row_grid(rows[3:-1])
    # The driver may hyphenate a model name differently from the registry. Use the already
    # checked identity, keeping both the raw card string and the registry's nominal bus.
    key = card.replace("NVIDIA ", "").replace("GeForce ", "")
    _, _, bus, ceiling = ceilings.ceiling(row, {key: gpu})
    levels = lat.read_text(encoding="utf-8").splitlines()
    header = re.fullmatch(rf"gpu {re.escape(card)} sms {sms} peak_bus_gbs (\d+) "
                          r"full_streamers (\d+) hops [1-9]\d*", levels[0] if levels else "")
    if not header or abs(int(header[1]) - bus) > 0.5:
        raise ValueError("latload: inconsistent board, nominal bandwidth or chase")
    # The curve reader averages repeated levels. Reject an incomplete pair or a CUDA error
    # before it can silently disappear from the mean.
    counts = [0, 2, 4, 8, 12, 16, 24, 32, 48, 64, int(header[2])]
    measured = [curves.ROW.fullmatch(s) for s in levels[1:-1]]
    expected = [n for n in counts for _ in range(2)]
    if any(m is None for m in measured) or [int(m[1]) for m in measured] != expected:
        raise ValueError("latload: incomplete load levels or invalid repeat")
    for m in measured:
        positive(float(m[4]), "latload chase time")
        n, gbps, share = int(m[1]), float(m[2]), float(m[3])
        # Both throughputs are rounded to whole GB/s, the share to hundredths.
        if (not 0 <= share <= 1 or not 0 <= gbps or (n == 0) != (gbps == 0)
                or abs(gbps / int(header[1]) - share) > 0.005 + 1 / int(header[1])):
            raise ValueError("latload: inconsistent bandwidth or share")
    _, latency = curves.curve(lat)
    lines = line.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != f"device {card} sms {sms} l2 {l2}":
        raise ValueError("lineprobe: inconsistent board or L2")
    visit_grid(lines[1:], sms)
    visit = curves.visit(line)
    if not 0 < ceiling <= 1 or len(latency) < 2 or latency[0][0] != 0:
        raise ValueError("invalid DRAM ceiling or unloaded latency")
    previous = -1
    for share, ns in latency:
        if not previous < share <= 1:
            raise ValueError("invalid or unordered latency curve")
        positive(ns, "loaded latency")
        previous = share
    if any(not 0 < y <= 1 for _, y in visit):
        raise ValueError("invalid visit share")
    return ceiling, latency, visit


def profile(inputs, pci_id, narrow=None):
    gpu = board(pci_id)
    cc, sms = gpu["cc"], gpu["sms"]
    arch = isa.arch_key(cc, None)
    isa_path = inputs / f"isa_probe_{arch}.txt"
    launch_path = inputs / f"launch_probe_{arch}.txt"
    warp_path = inputs / f"warp_inflight_{arch}.txt"
    ih, facts = isa.parse_run(isa_path.read_text(encoding="utf-8"))
    lh, launch = isa.parse_launch_run(launch_path.read_text(encoding="utf-8"))
    wh, rows = warp.parse_run(warp_path.read_text(encoding="utf-8"))
    for head in (ih, lh, wh):
        check_run(head, gpu, arch, ih)
    l2 = int(ih["l2_bytes"])
    if gpu.get("l2_mib") and l2 != round(gpu["l2_mib"] * 2**20):
        raise ValueError("ISA probe L2 size differs from the registry")

    # facts_row runs the chain-cap test using this very board's ISA latency. Its input is a
    # file, so give it a private one-row table. Never fall back to the compiled reference GPU.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "isa.json"
        row = isa.row_of(ih, facts, isa_path.name)
        path.write_text(json.dumps({"arches": {arch: row}}), encoding="utf-8")
        rates = warp.facts_row(wh, rows, warp_path.name, path)["facts"]

    ceiling, latency, visit = memory_curves(inputs, gpu, arch, ih["card"], l2)
    result = dict(schema="ninferno-lab-timing/1", pci_id=pci_id, cc=cc, sms=sms,
                  arch=arch, chip=gpu["chip"], ceil=ceiling, latency=latency, visit=visit)
    # Same names, units and optional fields as card_from in route_analyzer.cpp.
    for source, keys in (
        (facts, dict(mma_lat="mma_dependent_latency", hmma="mma_cycles_per_partition",
                     lat="lat_imad", l1lat="l1_latency_w1", l2lat_ns="l2_latency_ns_w1",
                     int_cyc="int32_cycles_per_warp_instruction", fp_cyc="fp32_cycles_per_warp_instruction",
                     shfl="lat_shfl", smem_lat="shared_latency", l1cyc="l1_ldg32_cycles_per_sm",
                     l2bpc="l2_bytes_per_sm_clock", dramlat="dram_latency_w1",
                     l2trip="l2_latency_w4" if "l2_latency_w4" in facts else "l2_latency_w1")),
        (launch, dict(node="node_ns", stream="stream_ns")),
        (rates, dict(l0="dram_stream_latency_ns", fill="warp_fill_bytes_per_clock",
                     bytes_per_clock_free="sm_dram_bytes_per_clock_free")),
    ):
        for name, key in keys.items():
            result[name] = positive(source[key]["value"], key)
    for name, key in (("imma_n", "imma_narrow_cycles_per_partition"),
                      ("imma_w", "imma_wide_cycles_per_partition")):
        if key in facts:
            result[name] = positive(facts[key]["value"], key)
    points = [(1, "1"), (sms, "sms"), (4 * sms, "4sms"), (1024, "1024"), (4096, "4096")]
    result["floor"] = sorted([n, positive(launch[key]["value"], key)] for n, suffix in points
                             if (key := "floor_ns_" + suffix) in launch)
    floor = result["floor"]
    if len({x for x, _ in floor}) != len(floor) or len(floor) < 2 or floor[0][0] != 1:
        raise ValueError("need distinct launch floors at two or more grid sizes")
    if narrow:
        nr = json.loads(narrow.read_text(encoding="utf-8"))
        if (not isinstance(nr, dict) or set(nr) != {"pci_id", "arch", "cap", "wf", "bank"} or
                nr["arch"] != arch or type(nr["pci_id"]) is not int or nr["pci_id"] != pci_id or
                type(nr["bank"]) is not int or nr["bank"] not in (4, 8)):
            raise ValueError("narrow facts need matching pci_id, arch, cap, wf and bank of 4 or 8")
        result["narrow"] = {key: positive(nr[key], key) for key in ("cap", "wf", "bank")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pci-id", type=lambda s: int(s, 0), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--narrow", type=Path, help="optional measured JSON with pci_id, arch, cap, wf, bank")
    parser.add_argument("--output", type=Path, help="write the timing profile here (default stdout)")
    args = parser.parse_args()
    try:
        doc = profile(args.inputs, args.pci_id, args.narrow)
        text = json.dumps(doc, allow_nan=False, sort_keys=True, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8", newline="\n")
        else:
            sys.stdout.write(text)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
