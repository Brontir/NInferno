"""Read ninferno-serve startup selections, not per-request kernel launches.

Call compact(server_start_event) once per arm. No input files or external dependencies.
Only generic projections seen at startup are reported. Grouped MoE dispatch and
runtime demotions (workspace, alignment, segments) are outside this manifest.
An absent inventory or unavailable decision gives null, never a successful zero.
Malformed or non-comparable inputs raise ValueError without quoting raw log data.
"""
import hashlib
import json
import re

_POLICY = "options.maintainer.route_policy"
_KEY = re.compile(r"[a-z0-9_]{1,48} (a16only|allowa8|allowa4) (store|add|swiglu) "
                  r"[1-9]\d*x[1-9]\d* of \d+ [a-zA-Z0-9_]{1,80} (speed|invariant)"
                  r"(?: planes\+(?:1[0-5]|\d),(?:1[0-5]|\d),(?:1[0-5]|\d))?", re.ASCII)
_ROUTE = re.compile(r"(?:none|scalar|ggml_vec(?:\.mma)?|ggml_mmq|"
                    r"(?:rmma|r8|w4a[48](?:ws)?|tiled|staged|nvfp4t|fp8b|i8)"
                    r"(?:\.[a-z0-9]+){1,6})", re.ASCII)
_FORMATS = frozenset("bf16 q8 q3k q4k q5k q6k iq4xs".split())


def _check(condition, why):
    if not condition:
        raise ValueError(why)


def _lines(text):
    _check(isinstance(text, str), "expected manifest text")
    result = {}
    for line in text.splitlines():
        key, sep, value = line.partition("\t")
        _check(key and sep and "\t" not in value and key not in result, "malformed or duplicate key")
        result[key] = value
    return result


def _section(d, canonical, name):
    prefix = name + "."
    embedded = {k: v for k, v in canonical.items() if k.startswith(prefix)}
    separate = _lines(d[name]) if d.get(name) is not None else {}
    _check(not (embedded and separate) or embedded == separate, "conflicting route sections")
    values = separate or embedded
    if not values:
        return None
    count = values.pop(prefix + "problems", "")
    match = re.fullmatch(r"(\d+)(?: \(no generic call before the fingerprint: the warm-up did not run\))?", count)
    _check(match and int(match[1]) == len(values), "invalid problem count")
    _check(all(k.startswith(prefix) and _KEY.fullmatch(k[len(prefix):]) for k in values),
           "malformed projection key")
    return {"routes." + k[len(prefix):]: v for k, v in values.items()}


def _parse(text, policy=None, target="relative"):
    """Expand width-only, C1 and C4 independently. Omitted lanes inherit width-only."""
    def item(raw):
        name, *attrs = raw.split(" ")
        _check(_ROUTE.fullmatch(name), "malformed route name")
        if policy is None or name == "none":
            _check(not attrs, "unexpected route suffix")
            return name, None
        fields = {}
        for attr in attrs:
            k, eq, v = attr.partition("=")
            _check(eq and v and k not in fields, "malformed route evidence")
            fields[k] = v
        _check(fields.get("policy") == policy and fields.get("authority") and fields.get("evidence"),
               "missing or contradictory selection authority")
        active = fields["authority"] == target
        if fields["authority"] in ("shortlist", "relative"):
            _check(fields["authority"] == policy, "authority does not match policy")
        _check(not active or (policy == target and fields["evidence"] == ("measured" if target=="shortlist" else "predicted")),
               "invalid relative authority")
        return name, active

    parts = text.split("; ")
    pre = re.fullmatch(r"prefill ([1-9]\d*) (.+)", parts.pop())
    _check(pre and parts, "missing prefill or decode decision")
    lanes = {}
    for i, part in enumerate(parts):
        if i == 0:
            lane = 0
        elif part.startswith("one lane "):
            lane, part = 1, part[9:]
        elif part.startswith("several lanes "):
            lane, part = 4, part[14:]
        else:
            raise ValueError("invalid lane clause")
        _check(lane not in lanes, "duplicate lane clause")
        run = lanes[lane] = []
        for term in part.split(", "):
            match = re.fullmatch(r"(\d+)-(\d+) (.+)", term)
            _check(match and int(match[1]) == len(run)+1 <= int(match[2]) <= 16,
                   "inconsistent decode widths")
            run.extend([item(match[3])] * (int(match[2])-len(run)))
        _check(len(run) == 16, "incomplete decode widths")
    seq = [entry for lane in (0, 1, 4) for entry in lanes.get(lane, lanes[0])]
    seq.append(item(pre[2]))
    _check(not seq[-1][1], "relative selection during prefill")
    return int(pre[1]), tuple(name for name, _ in seq), tuple(active for _, active in seq)


def _digest(canonical):
    # Compare decision inputs without exporting paths, identifiers, taint text or prompts.
    fields = {k: v for k, v in canonical.items()
              if k not in (_POLICY, "sources.shortlist") and k.partition(".")[0] in {"build","facts","options","plan","sources","taint"}}
    marks = [m for m in fields.pop("taint.maintainer", "").split(",") if m and m != "route_policy"]
    if marks:
        fields["taint.maintainer"] = ",".join(marks)
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def compact(event):
    """Return policy, board class, redacted input digest, route lines and coverage."""
    _check(isinstance(event, dict) and event.get("event") == "server_start", "expected server_start")
    d = event.get("decision")
    _check(isinstance(d, dict), "missing decision")
    c = _lines(d.get("canonical"))
    _check(c.get("schema") == "ninferno-fingerprint/1" and d.get("schema", c["schema"]) == c["schema"],
           "unknown decision schema")
    policy = c.get(_POLICY)
    _check(policy in ("evidence", "relative", "shortlist"), "unexpected policy")
    def number(key):
        value = c.get(key)
        if value in (None, "unknown"):
            return None
        _check(re.fullmatch(r"[0-9]+", value), "malformed board or plan field")
        return int(value)
    major, minor = number("facts.cc_major"), number("facts.cc_minor")
    cc = None if major is None or minor is None else major*10 + minor
    chip = c.get("facts.chip")
    _check(chip is None or re.fullmatch(r"[a-zA-Z0-9_.-]{1,24}", chip), "invalid board class")
    arch = number("build.arch")
    board = dict(chip=chip, cc=cc, sms=number("facts.sms"),
                 pci_id=number("facts.pci_device_id"), build_arch=arch)
    # Preserve the driver's input only when the engine actually consumed it.
    # With no registered PCI row a replay using only the id has zero rates.
    memory = number("facts.global_bytes")
    if memory is not None:
        board["global_bytes"] = memory
    driver = {key: number("facts.driver." + key)
              for key in ("sm_clock_khz", "memory_clock_khz", "memory_bus_bits")}
    if any(v is not None for v in driver.values()):
        _check(all(v is not None for v in driver.values()), "incomplete driver facts")
        board["driver"] = dict(driver, l2_bytes=number("facts.l2_bytes") or 0)
    protected = (cc is not None and (cc not in (80, 86, 89, 120) or arch not in (None, cc))
                 or c.get("facts.feature.mma_bf16_native") == "0"
                 or c.get("facts.machine.mma_slow") == "1"
                 or c.get("options.maintainer.decode_route", "auto") != "auto")
    routes = _section(d, c, "routes")
    evidence = _section(d, c, "route_evidence")
    _check(routes is None or evidence is None or routes.keys() == evidence.keys(),
           "route/evidence inventory mismatch")
    chunk = number("plan.prefill_chunk")
    digest = c.get("sources.shortlist")
    if policy == "shortlist":
        _check(digest and re.fullmatch(r"shortlist\.json sha256:[a-f0-9]{64}", digest),
               "missing shortlist digest")
    else:
        _check(digest is None, "unexpected shortlist source")
    shortlist_masks = {} if evidence and routes else None
    masks = {} if evidence and routes else None
    for key, line in (routes or {}).items():
        size, seq, _ = _parse(line)
        if chunk is None:
            chunk = size
        _check(chunk == size, "prefill chunk differs from plan")
        if evidence:
            n, names, flags = _parse(evidence[key], policy)
            _check((size, seq) == (n, names), "route/evidence decision mismatch")
            # A 48-bit mask per problem, by width, C1 then C4. No donor strings.
            masks[key] = sum(1 << i for i, active in enumerate(flags) if active)
            short = _parse(evidence[key], policy, "shortlist")[2]
            shortlist_masks[key] = sum(1 << i for i, active in enumerate(short) if active)
            _check(not (protected and (masks[key] or shortlist_masks[key])), "override on protected board")
    count = len(routes) if routes is not None else None
    # A content digest of what the artifact was converted from. No path or machine identifier.
    model = c.get("options.source_identity")
    if not (isinstance(model, str) and re.fullmatch(r"[0-9a-f]{64}", model)):
        model = None
    return dict(policy=policy, board=board, inputs_sha256=_digest(c), problems=count,
                scope="generic_startup",
                status="missing" if count is None else "empty" if count == 0 else "ok",
                model_identified=bool(c.get("options.source_identity")), source_identity=model,
                protected=protected,
                prefill_chunk=chunk, routes=routes, relative_masks=masks,
                shortlist_masks=shortlist_masks, shortlist_source=digest)
