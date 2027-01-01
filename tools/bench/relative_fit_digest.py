"""Compute the kernel and feature identity embedded in a relative-selector fit."""

import gzip
import hashlib
import json
from pathlib import Path
import re
import struct


ROOT = Path(__file__).resolve().parents[2]
RULES = "src/ops/generic/relative_fit_inputs.txt"
GLOB = re.compile(r"([A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*)/\*\.(cu|cuh|h|txt)")
EXACT = re.compile(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)+")
# The ring tile's sources and the wide tile's, which the rules' globs match too. No input of the
# ranking describes them, so no race of a fit timed them: a change of either leaves the fit's
# kernels as they were. The route duel times the ring, and keeps its winners under duel_digest
# beside the fit's kernels.
RING = "src/ops/generic/generic_ring"
WIDE = "src/ops/generic/generic_wide"
# The ops with kernels of their own for a registered shape, which the duel times too.
OWN = ("attn_input_proj", "gdn_input_proj", "linear", "linear_add", "linear_swiglu")


def selected_inputs(root=ROOT):
    """Return unique repository-relative input paths in serialization order."""
    paths = {RULES}
    for rule in (root / RULES).read_text(encoding="utf-8").splitlines():
        if not rule or rule.startswith("#"):
            continue
        pattern = GLOB.fullmatch(rule)
        if pattern:
            directory, suffix = pattern.groups()
            matches = {
                path.relative_to(root).as_posix()
                for path in (root / directory).rglob(f"*.{suffix}")
                if path.is_file() and path.name.endswith(f".{suffix}")
            }
            if not matches:
                raise ValueError(f"No relative-fit inputs match {rule}")
            paths.update(matches)
        elif (EXACT.fullmatch(rule) and not {".", ".."}.intersection(rule.split("/"))
              and rule.split("/")[-1] != "relative_model.inc"):
            if not (root / rule).is_file():
                raise ValueError(f"Missing relative-fit input {rule}")
            paths.add(rule)
        else:
            raise ValueError(f"Invalid relative-fit input {rule}")
    return sorted(path for path in paths if not path.startswith((RING, WIDE)))


def source_digest(root, paths):
    # Keep the manifest serialization in sync with relative_fit_digest.cmake.
    manifest = hashlib.sha256()
    for path in paths:
        content = (root / path).read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(content).hexdigest()
        manifest.update(f"{digest}  {path}\n".encode())
    return manifest.hexdigest()


def kernel_digest(root=ROOT):
    return source_digest(root, selected_inputs(root))


def ring_digest(root=ROOT):
    """The ring tile alone: the ranking orders it, and kernel_digest leaves it out."""
    ring = root / RING
    return source_digest(root, sorted(path.relative_to(root).as_posix()
                                      for path in ring.parent.glob(f"{ring.name}*")))


def input_sample(archives):
    """{architecture: [(query, routes)]}: one race of every format, policy, width and kernel family
    the archives hold, the first by its text. What input_requests asks of them is the inputs the
    fit reads, seen a kernel family at a time.
    """
    first = {}
    for path in archives:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                query = json.dumps(row["query"], sort_keys=True)
                for route in row["times_us"]:
                    key = (row["arch"], row["query"]["format"], row["query"]["policy"],
                           row["query"]["tokens"], route.split(".")[0])
                    if key not in first or (query, route) < first[key]:
                        first[key] = (query, route)
    calls = {}
    for (arch, *_), (query, route) in first.items():
        calls.setdefault(arch, {}).setdefault(query, set()).add(route)
    return {arch: [(json.loads(query), sorted(routes)) for query, routes in sorted(held.items())]
            for arch, held in calls.items()}


def input_requests(sample):
    """The host tool's questions for the inputs of an architecture's sample."""
    return [dict(query, relative=True, features_for=routes) for query, routes in sample]


def input_digest(sample, answers):
    """The identity of the inputs a host gives the sample: what the trees of a fit were grown on.

    The stale probe of a start (relative_probe_digest) asks eight calls. This one is for the host
    test, which says when the stored fit is not the one the documented command writes.
    """
    lines = []
    for (query, routes), answer in zip(sample, answers, strict=True):
        for route, inputs in zip(routes, answer["relative_inputs"], strict=True):
            bits = "none" if inputs is None else struct.pack(f"<{len(inputs)}f", *inputs).hex()
            lines.append(f"{json.dumps(query, sort_keys=True)} {route} {bits}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def duel_inputs(root=ROOT):
    """The ring tile, with the host's laws of its launch, and the registered shapes' own kernels."""
    ring = root / RING
    paths = list(ring.parent.glob(f"{ring.name}*"))
    for op in OWN:
        paths += [path for path in (root / "src/ops" / op).rglob("*")
                  if path.is_file() and path.suffix in (".cu", ".cuh", ".h")]
    return sorted(path.relative_to(root).as_posix() for path in paths)


def duel_digest(root=ROOT):
    return source_digest(root, duel_inputs(root))


# The frozen archive predates per-row identities. Its races were timed on the kernels below:
# native exporters of these kernels reproduced the reviewed reference fit byte for byte. The
# identities are restated from that same checkout for the wider source list of
# relative_fit_inputs.txt (every dense family, not only the first fit's), which names the
# same kernels by another digest. Permit them only for that exact archive. Never infer an
# identity for an unlabelled race from the executable supplied at refit time.
HISTORICAL_ARCHIVE = "4d144326364025bbb35407c4bf52c70498883243f5f469e193dc06f83d3dba7d"
HISTORICAL_KERNELS = {
    86: "964c704a04eab3a508d4db73a9f995a1ba250314f0ad11db7cad69f1165512b9",
    89: "7ee4864c4d0a7b915e9a69a9fafeca390c2452e5dcc1cd45e978e166642731b7",
    120: "09003ecde6d6b5277de76abfd6c7714e36d896212b85e674656f99332c739396",
}


def measurement_identity(row, historical=False):
    if type(row.get("arch")) is not int or row["arch"] <= 0:
        raise ValueError("missing or malformed measurement architecture")
    key = HISTORICAL_KERNELS.get(row["arch"]) if historical else row.get("fit_kernel_sha256")
    if not isinstance(key, str) or re.fullmatch(r"[a-f0-9]{64}", key) is None:
        raise ValueError("missing or malformed measurement identity")
    return key


def fit_menu(reply, arch, expected_digest):
    """Match the source checkout. Return the admitted menu.

    The exporter's kernels may differ from the ones the races timed: the fit records the
    races' kernels, and a build of other kernels says a refit is due (relative_fit_raced).
    """
    if reply.get("fit_arch") != arch or reply.get("fit_source_sha256") != expected_digest:
        raise ValueError(f"feature exporter does not match the current build for SM{arch}")
    routes = reply.get("fit_candidates")
    if (not isinstance(routes, list) or not all(isinstance(r, str) and r for r in routes)
            or len(set(routes)) != len(routes)):
        raise ValueError("invalid feature admission list")
    return set(routes)


def feature_identity(reply):
    """The exporter's own identity: the trees are bound to it, the races are not."""
    key = reply.get("fit_feature_sha256")
    if not isinstance(key, str) or re.fullmatch(r"[a-f0-9]{64}", key) is None:
        raise ValueError("missing or malformed feature identity")
    return key


def fit_scope(queries):
    """The cells the races cover: (arch, format) -> widest measured token count.

    queries: (arch, query) of the races that entered the fit. A race the ranking cannot
    enter (no admitted menu, fewer than two described routes) widens no cell.

    The generated fit carries this table, and the selector scores no call outside it.
    A new board generation, format or width enters the scope with its races, not with code.
    The activation policy is no key: an A16 menu is a subset of the format's A8 menu.
    """
    cells = {}
    for arch, query in queries:
        key = (arch, query["format"])
        cells[key] = max(cells.get(key, 0), query["tokens"])
    return sorted(cells.items())


def race_limits(arguments):
    """{weight format, None for every one: the widest race a fit takes} of --max-tokens."""
    limits = {}
    for argument in arguments:
        form, _, tokens = argument.rpartition("=")
        if not tokens.isdecimal() or int(tokens) < 1 or (form or None) in limits:
            raise ValueError(f"--max-tokens {argument}: one [FORMAT=]TOKENS a format")
        limits[form or None] = int(tokens)
    return limits


def within(limits, query):
    """Whether the fit takes a race of this width."""
    return all(query["tokens"] <= limits[form] for form in (None, query["format"])
               if form in limits)


def limit_lines(limits):
    """The header lines of relative_model.inc naming the races a fit left out by width."""
    return [f"// {f'{form} races' if form else 'Races'} wider than {limits[form]} tokens left out."
            for form in sorted(limits, key=lambda form: form or "")]


def scope_lines(cells):
    """The scope table of relative_model.inc, in the order fit_scope returns."""
    if not cells:
        raise ValueError("a fit without races has no scope")
    return ["// The races' scope: architecture, weight format, widest measured width.",
            "constexpr FitCell kFitCells[] = {",
            *(f'    {{{arch}, "{fmt}", {tokens}}},' for (arch, fmt), tokens in cells),
            "};"]


def board_lines(boards, carried):
    """The board tables of relative_model.inc: the raced boards, the widths carried past them.

    boards: {(arch, inputs): name}, a raced board by what the trees read of it (the host
    tool's relative_board) with its chip and multiprocessors for the reader; carried:
    relative_fit_folds.carried_bands' rows.
    """
    if not boards:
        raise ValueError("a fit without races holds no board")

    def number(value):
        text = format(float(value), ".9g")
        return text + ("f" if "." in text or "e" in text else ".0f")

    return ["// The boards the races timed: architecture, then what the trees read of the board",
            "// (multiprocessors, DRAM GB/s, clock GHz, L2 bytes a multiprocessor, BF16 MMA",
            "// emulated, slow).",
            "constexpr FitBoard kFitBoards[] = {",
            *(f"    {{{arch}, {{{', '.join(map(number, inputs))}}}}}, // {boards[arch, inputs]}"
              for arch, inputs in sorted(boards)),
            "};",
            "// The widths the fit is carried to another board of an architecture: those every",
            "// held-out board of it ranked better than the evidence walk (0: no upper bound).",
            f"constexpr std::array<FitCarry, {len(carried)}> kFitCarried = {{{{",
            *(f"    {{{arch}, {low}, {high or 0}}}," for arch, low, high in carried),
            "}};"]


if __name__ == "__main__":
    print(kernel_digest())
