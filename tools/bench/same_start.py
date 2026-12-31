#!/usr/bin/env python3
"""Did two servers start alike? Read before their speeds are compared.

    python3 tools/bench/same_start.py before=a.log after=b.log [before=c.log ...]

Prints what each arm's start chose, from its log: the file, the KV format and tokens, the prefill
chunk, the activations, the drafter with its bounds under load, its side drafts and stopping chains,
the longest request, the cached states and the weight walk. Then "SAME START", or the names of what
differs. A change of a choice that leaves both starts alike is not measured by the pair: what stands
between its speeds is the noise between two builds (docs/maintainer/validation-protocol.md).
Arms given more than once must have started alike each time; a start that did not is said.
Standard library only.
"""
from __future__ import annotations

import re
import sys

# name -> (what the line says before it, the value). The last match counts: a start may report a
# plan and then the one it moved to.
FIELDS = {
    "file": r"cached artifact \S*/([^/\s]+)\.ninferno",
    "kv": r"capacity \| KV [\d,]+ tokens, (.+?), (?:auto|explicit)",
    "kv tokens": r"capacity \| KV ([\d,]+) tokens",
    "activations": r"capacity \|.*?\| activations (\w+)",
    "chunk": r"plan \| rung .*?chunk (\d+)",
    "contexts": r"plan \| rung \d+ of \d+: ([\d,]+ tokens x \d+ context)",
    "cached states": r"context cache \| \d+ active \+ (\d+)",
    "drafter": r"speculation \| serves (\S+)",
    "bounds": r"speculation \| serves .*?load bounds (\S+)",
    "side drafts": r"speculation \| side drafts (\S+)",
    "chains": r"speculation \| a chain of (.*? drafts on, to \d+ drafts, while its chance is [\d.]+)",
    "weight walk": r"weight walk \|.*?: (on|off)\b",
}


def start_of(log: str) -> dict[str, str]:
    """{field: value} of a server's log, "-" where the start does not say."""
    out = {}
    for name, form in FIELDS.items():
        found = re.findall(form, log)
        out[name] = "-" if not found else "; ".join(dict.fromkeys(found)) \
            if name == "chains" else found[-1]
    return out


def differences(starts: list[dict[str, str]]) -> list[str]:
    return [name for name in FIELDS if len({s[name] for s in starts}) > 1]


def report(arms: dict[str, list[dict[str, str]]]) -> str:
    lines = []
    for arm, starts in arms.items():
        said = ", ".join(f"{name} {value}" for name, value in starts[0].items() if value != "-")
        lines.append(f"{arm}: {said or 'NO START IN THE LOG'}")
        moved = differences(starts)
        if moved:
            lines.append(f"  its {len(starts)} starts are not alike: {', '.join(moved)}")
    first = [starts[0] for starts in arms.values()]
    if len(first) > 1:
        differs = differences(first)
        lines.append("DIFFERS IN: " + ", ".join(differs) if differs else
                     "SAME START: this pair measures the noise between two builds, no choice")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    arms: dict[str, list[dict[str, str]]] = {}
    for arg in argv:
        arm, eq, path = arg.partition("=")
        if not eq or not arm or not path:
            print(__doc__, file=sys.stderr)
            return 2
        with open(path, encoding="utf-8", errors="replace") as log:
            arms.setdefault(arm, []).append(start_of(log.read()))
    if not arms:
        print(__doc__, file=sys.stderr)
        return 2
    print(report(arms))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
