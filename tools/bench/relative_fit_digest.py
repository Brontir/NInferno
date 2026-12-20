"""Compute the kernel and feature identity embedded in a relative-selector fit."""

import hashlib
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
RULES = "src/ops/generic/relative_fit_inputs.txt"
GLOB = re.compile(r"([A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*)/\*\.(cu|cuh|h|txt)")
EXACT = re.compile(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)+")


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
    return sorted(paths)


def kernel_digest(root=ROOT):
    # Keep the manifest serialization in sync with relative_fit_digest.cmake.
    manifest = hashlib.sha256()
    for path in selected_inputs(root):
        content = (root / path).read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(content).hexdigest()
        manifest.update(f"{digest}  {path}\n".encode())
    return manifest.hexdigest()


# These historical rows predate measurement identities. Permit only a byte-exact
# reproduction against the reviewed native reference. Never infer a new identity
# for an unlabelled race from the executable supplied at refit time.
HISTORICAL_ARCHIVE = "4d144326364025bbb35407c4bf52c70498883243f5f469e193dc06f83d3dba7d"
HISTORICAL_REFERENCE = {
    86: "6c399d8bdfe4667660429230571ca0687423ec76bc03cd5da4ce7c12c0287855",
    89: "eaf5105343a074a8d9629e67aed641f1a95feeb368ca4655526847ae952291b3",
    120: "3cd625d8262346ce9f0412925c5a755d7053cc088e1d40d8c9b60b9e073bacd8",
}


def measurement_identity(row, historical=False):
    if type(row.get("arch")) is not int or row["arch"] <= 0:
        raise ValueError("missing or malformed measurement architecture")
    key = HISTORICAL_REFERENCE.get(row["arch"]) if historical else row.get("fit_kernel_sha256")
    if not isinstance(key, str) or re.fullmatch(r"[a-f0-9]{64}", key) is None:
        raise ValueError("missing or malformed measurement identity")
    return key


def fit_menu(reply, arch, expected_digest, measurement):
    """Match both the source checkout and the measured kernel/feature set."""
    if reply.get("fit_arch") != arch or reply.get("fit_source_sha256") != expected_digest:
        raise ValueError(f"feature exporter does not match the current build for SM{arch}")
    if reply.get("fit_kernel_sha256") != measurement:
        raise ValueError(f"measurement identity differs for SM{arch}, collect new races")
    routes = reply.get("fit_candidates")
    if (not isinstance(routes, list) or not all(isinstance(r, str) and r for r in routes)
            or len(set(routes)) != len(routes)):
        raise ValueError("invalid feature admission list")
    return set(routes)


def fit_scope(queries):
    """The cells the races cover: (arch, format) -> widest measured token count.

    The generated fit carries this table, and the selector scores no call outside it.
    A new board generation, format or width enters the scope with its races, not with code.
    The activation policy is no key: an A16 menu is a subset of the format's A8 menu.
    """
    cells = {}
    for arch, query in queries:
        key = (arch, query["format"])
        cells[key] = max(cells.get(key, 0), query["tokens"])
    return sorted(cells.items())


def scope_lines(cells, serve_tokens):
    """The scope table of relative_model.inc, in the order fit_scope returns."""
    if not cells or not 1 <= serve_tokens <= max(tokens for _, tokens in cells):
        raise ValueError("the served width must lie inside the measured widths")
    return ["// The races' scope: architecture, weight format, widest measured width.",
            "constexpr FitCell kFitCells[] = {",
            *(f'    {{{arch}, "{fmt}", {tokens}}},' for (arch, fmt), tokens in cells),
            "};",
            "// The widest call whose ranked answer passed the end-to-end gate and is served.",
            f"constexpr int kFitServeTokens = {serve_tokens};"]


if __name__ == "__main__":
    print(kernel_digest())
