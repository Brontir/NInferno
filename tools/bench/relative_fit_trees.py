"""The trees of a stored relative fit (relative_model.inc), read back as the engine walks them.

The fitter writes the trees and the engine scores with them. This reader is the third party:
a test gives it the float32 inputs the host tool exports and compares its sum with the score
the host tool reports, so the engine can add nothing to a fit that the fit's own validation
and margin did not score.
"""
import re
import struct

_ROOTS = re.compile(r"constexpr std::uint16_t kRoots\[\] = \{(.*?)\};", re.S)
_NODES = re.compile(r"constexpr Node kNodes\[\] = \{(.*?)\};", re.S)
_NODE = re.compile(r"\{(\S+?)f, (\d+), (-?\d+)\}")


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def read(text):
    """(roots, nodes) of a relative_model.inc: a node is (value, right, feature)."""
    roots, nodes = _ROOTS.search(text), _NODES.search(text)
    if not roots or not nodes:
        raise ValueError("not a relative fit")
    roots = [int(index) for index in roots.group(1).replace("\n", " ").split(",") if index.strip()]
    nodes = [(float32(float(value)), int(right), int(feature))
             for value, right, feature in _NODE.findall(nodes.group(1))]
    if not roots or not nodes or max(roots) >= len(nodes):
        raise ValueError("a root outside the fit's nodes")
    return roots, nodes


def score(fit, inputs):
    """The trees' sum for one candidate's inputs; lower is better within a call."""
    roots, nodes = fit
    inputs = [float32(value) for value in inputs]
    total = 0.0
    for index in roots:
        value, right, feature = nodes[index]
        while feature >= 0:
            index = index + 1 if inputs[feature] <= value else right
            value, right, feature = nodes[index]
        total += value
    return total
