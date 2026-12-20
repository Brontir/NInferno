"""The route policy of a start that names none, read from the engine's own definition.

A bench tool that passes no --route-policy, or checks what a default start reports, asks
here instead of spelling the name, so a change of the release's policy
(include/ninferno/option_enums.h kReleaseRoutePolicy) moves every tool with it.
"""
from pathlib import Path
import re

_HEADER = Path(__file__).resolve().parents[2] / "include/ninferno/option_enums.h"
_RELEASE = re.compile(r"\bkReleaseRoutePolicy\s*=\s*RoutePolicy::(\w+);")
# The run-id suffix the route tuner gives an arm that is not the release's (route_tune_tool.cpp).
_ARM = re.compile(r"-policy\.([a-z]+)")


def release_route_policy(header=_HEADER):
    match = _RELEASE.search(header.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"{header}: no kReleaseRoutePolicy")
    return match.group(1).lower()


def run_route_policy(run):
    """The policy a route-tune run selected under, from its run id."""
    arm = _ARM.search(run)
    return arm.group(1) if arm else release_route_policy()
