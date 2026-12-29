#!/usr/bin/env python3
"""Unit tests of tools/audit/projection_policy_lint.py, and the tree is clean."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "projection_policy_lint", ROOT / "tools" / "audit" / "projection_policy_lint.py")
lint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lint)

HANDED_ON = {
    "parameter": "linear(x, weight, out, policy, workspace, stream);",
    "member": "ops::linear_add(x, w.down.weight, residual, layer.down.policy, work, stream);",
    "own_name": "detail::generic::run(call, qk_policy, workspace, stream);",
    "function": "ops::linear(x, p.weight, out, policy_of(p, activations), work_, stream);",
    "function_of_a_call": "linear(x, w, out, effective_policy(use(id).policy, mode), work, stream);",
    "choice": "linear(x, w, out, verify ? ops::verify_linear_policy(p.policy) : p.policy, work, s);",
    "lines": "gdn_input_proj(x_flat, weight, projected, z_flat, policy,\n"
             "               workspace, stream);",
}
DROPPED = {
    "other_gate": "shared_gate(x, weight, out, arena, stream);",
    "left_out": "gdn_input_proj(x_flat, weight, projected, z_flat, stream);",
    "constant": "ops::linear(x, w, out, LinearPolicy::A16Only, workspace, stream);",
    "constant_in_a_choice":
        "linear(x, w, out, exact ? LinearPolicy::A16Only : policy, workspace, stream);",
    "generic": "generic::run(call, LinearPolicy::AllowA8, workspace, stream);",
    "in_a_comment": "linear(x, w, out, /* policy */ workspace, stream);",
    "another_name": "linear(x, w, out, policy_workspace, stream);",
}
NO_CALL = {
    "declaration": "void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);",
    "comment": "// linear(x, w, out, stream) computes BF16 activations",
    "string": 'throw std::invalid_argument("linear(x, w, out, stream): no shape");',
    "loader": "p.linear(w.down);",
    "another_function": "linear_fit(x, w, out, stream);",
}


def flagged(text, allow=None):
    return lint.findings([("src/a.cpp", text)], allow or {})


class ProjectionPolicyLint(unittest.TestCase):
    def test_calls(self):
        for name, text in {**HANDED_ON, **NO_CALL}.items():
            with self.subTest(name):
                self.assertEqual(flagged(text), [])
        for name, text in DROPPED.items():
            with self.subTest(name):
                self.assertEqual(len(flagged("\n" + text)), 1)
                self.assertTrue(flagged("\n" + text)[0].startswith("src/a.cpp:2: "))

    def test_exceptions(self):
        allow = {"src/a.cpp": (("linear(x, head,", "why"),)}
        self.assertEqual(flagged("linear(x, head, out, stream);", allow), [])
        # Another call of the file is not covered, and an exception goes with its call.
        self.assertEqual(len(flagged("linear(x, head, out, s); linear(x, w, out, s);", allow)), 1)
        self.assertIn("is gone", flagged("linear(x, head, out, policy, s);", allow)[0])

    def test_tree(self):
        self.assertEqual(lint.findings(lint.tree(ROOT)), [])


if __name__ == "__main__":
    unittest.main()
