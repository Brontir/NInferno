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


def fit_menu(reply, arch, expected_digest):
    """Reject feature exporters from the wrong architecture or source tree."""
    if reply.get("fit_arch") != arch or reply.get("fit_kernel_sha256") != expected_digest:
        raise ValueError(f"feature exporter does not match the current build for SM{arch}")
    routes = reply.get("fit_candidates")
    if (not isinstance(routes, list) or not all(isinstance(r, str) and r for r in routes)
            or len(set(routes)) != len(routes)):
        raise ValueError("invalid feature admission list")
    return set(routes)


if __name__ == "__main__":
    print(kernel_digest())
