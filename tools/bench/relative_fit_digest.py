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


# The frozen archive predates per-row identities. Its races were timed on the kernels below:
# native exporters with these kernel identities reproduced the reviewed reference fit byte for
# byte (the combined identity of the first fit, before kernels and features were told apart).
# Permit only a refit of that exact archive against them. Never infer an identity for an
# unlabelled race from the executable supplied at refit time.
HISTORICAL_ARCHIVE = "4d144326364025bbb35407c4bf52c70498883243f5f469e193dc06f83d3dba7d"
HISTORICAL_KERNELS = {
    86: "3eb05ca024c632ddd1062294886b8eddbe4efb10eaee0a190c8ba8985ee1566e",
    89: "e829d12054e4529282e8c1dd7619f934c42901807a6e124b73249214cd8dd5cb",
    120: "fdcda884f0cbd8de337725b6bd11a44c1385bf4f67400c4dc886eeb1ca6cf89a",
}


def measurement_identity(row, historical=False):
    if type(row.get("arch")) is not int or row["arch"] <= 0:
        raise ValueError("missing or malformed measurement architecture")
    key = HISTORICAL_KERNELS.get(row["arch"]) if historical else row.get("fit_kernel_sha256")
    if not isinstance(key, str) or re.fullmatch(r"[a-f0-9]{64}", key) is None:
        raise ValueError("missing or malformed measurement identity")
    return key


def fit_menu(reply, arch, expected_digest, measurement):
    """Match the source checkout and the measured kernels. Return the admitted menu."""
    if reply.get("fit_arch") != arch or reply.get("fit_source_sha256") != expected_digest:
        raise ValueError(f"feature exporter does not match the current build for SM{arch}")
    if reply.get("fit_kernel_sha256") != measurement:
        raise ValueError(f"measured kernels differ for SM{arch}, collect new races")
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
