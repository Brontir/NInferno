"""The route policy of a start that names none, read from the engine's own definition.

A bench tool that passes no --route-policy, or checks what a default start reports, asks
here instead of spelling the name, so a change of the release's policy
(include/ninferno/option_enums.h kReleaseRoutePolicy) moves every tool with it.
"""
from pathlib import Path
import re

_HEADER = Path(__file__).resolve().parents[2] / "include/ninferno/option_enums.h"
_RELEASE = re.compile(r"\bkReleaseRoutePolicy\s*=\s*RoutePolicy::(\w+);")
# The policy the route tuner selected under, in every run id it writes (route_tune_tool.cpp).
_ARM = re.compile(r"-policy\.([a-z]+)")


def release_route_policy(header=_HEADER):
    match = _RELEASE.search(header.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"{header}: no kReleaseRoutePolicy")
    return match.group(1).lower()


def run_route_policy(run, unlabelled=None):
    """The policy a route-tune run selected under, from its run id.

    A tuner before the label was unconditional wrote none for the release's policy of its
    day, which was legacy, then evidence, then relative. Such a run id names no policy:
    `unlabelled` is what the caller knows of the archive, and without it the run is refused.
    """
    arm = _ARM.search(run)
    if arm:
        return arm.group(1)
    if unlabelled is None:
        raise ValueError(f"run {run} names no route policy: it predates the label, say which "
                         "policy it selected under (--unlabelled-policy)")
    return unlabelled
