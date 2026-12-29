#!/usr/bin/env python3
"""Fail on a projection called with another precision than the artifact allows its weight.

An artifact records, for every input of a matrix, the activation precision its projection may use
(models/common/weight_use.h). The loader hands it to the prepared weight, and every op between the
model and the kernels has to hand it on: a call that leaves it out, or names one itself, computes
what the artifact did not ask for, and nothing fails. The Q8 GDN input projection ran BF16
activations at every width that way, whatever its GGUF allowed.

Read: every call in src/ of an op that projects through a weight (OPS), as text. A call is right
when one of its arguments is the policy it was given: a name that ends in `policy` (`policy`,
`single.policy`, `qk_policy`), or a function of that name (`policy_of(...)`). A call without one, or
with a `LinearPolicy::` constant, has to stand in ALLOW with its reason. An entry is how the call
begins: another call is not covered by it, and an entry whose call is gone has to go too.

Not seen: a policy of another weight handed on (`first.policy` for `second.weight`), and calls
through a pointer or a macro.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = {".h", ".cpp", ".cu", ".cuh"}
OPS = ("linear", "linear_release_next", "linear_add", "linear_swiglu", "linear_geglu", "linear_pair",
       "linear_relu2", "attn_input_proj", "gdn_input_proj", "gdn_input_proj_conv_snapshot",
       "shared_gate")
# Besides the ops, the generic path's own entry: `generic::run(call, policy, workspace, stream)`.
CALL = re.compile(r"(?<![\w.>:])((?:\w+::)*)(" + "|".join(OPS) + r")\s*\(|(?<![\w.>])((?:\w+::)*generic::run)\s*\(")
POLICY = re.compile(r"policy(?:_of)?(?:\((?:[^()]|\([^()]*\))*\))?$")
PARAMETER = re.compile(r"^(?:const\s+)?(?:\w+::)*(?:Tensor|Weight|Call|WeightInput)\s*[&*]")

NARROW = ("the BF16 schedule of the op's own plan, on the generic path at the widths where it is the "
          "faster one (fp8_narrow_generic)")
PAIR = ("a pair of the fixed Q4 and Q5 parents: its kernels compute BF16 activations, and "
        "prefill_a8_policy alone moves it to int8 inside a prefill")
INVARIANT = "an A16 schedule of the op's own plan, on the generic path under the invariant profile"
DRAFTER = ("the drafter's fused Q/K/V kernel computes BF16 activations; its other banks take "
           "drafter_linear_policy")
KV_PAIR = "linear_pair computes BF16 activations whatever its weights allow: a drafter's K and V"
CONVOLUTION = "the drafter's grouped convolution projects in BF16, as its fused kernels do"
OVERLOAD = "the overload without a policy is the A16 op by its contract; a call of it is flagged"

# path -> (how the call begins, why it does not hand a policy on)
ALLOW = {
    "src/models/qwen3_5/execution/attention.cpp": (
        ("attn_input_proj(hidden, pair->first, pair->second,", PAIR),),
    "src/models/qwen3_5/execution/draft.cpp": (
        ("attn_input_proj(branch.prepared.view(", DRAFTER),
        ("attn_input_proj(roots.hidden, weight.query_key_value.weight,", DRAFTER),
        ("linear_pair(context, weight.context_key.weight,", KV_PAIR),
        ("linear_pair(layer_context, weight.context_key.weight,", KV_PAIR)),
    "src/models/qwen3_5/execution/gdn.cpp": (
        ("gdn_input_proj(hidden, pair->first, pair->second,", PAIR),
        ("gdn_input_proj_conv_snapshot(hidden, pair->first, pair->second,", PAIR)),
    "src/models/qwen3_5/execution/mtp.cpp": (
        ("linear_pair(hidden, (*parameters.rows)[1].weight,", KV_PAIR),),
    "src/ops/attn_input_proj/fp8/fp8_attn_input_plan.cpp": (
        ("generic::run(call, LinearPolicy::A16Only,", INVARIANT),),
    "src/ops/gdn_input_proj/fp8/fp8_gdn_input_plan.cpp": (
        ("generic::run(call, LinearPolicy::A16Only,", INVARIANT),),
    "src/ops/linear/fp8/fp8_dispatch.cpp": (
        ("generic::run(generic::store_call(x, weight, out), LinearPolicy::A16Only,", NARROW),),
    "src/ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.cpp": (
        ("generic::run(generic::swiglu_call(x, weight, out), LinearPolicy::A16Only,", NARROW),),
    "src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.cpp": (
        ("linear(x, weight, destination, LinearPolicy::A16Only,",
         "the plan's A16 route, projected and then gated"),),
    "src/ops/linear_swiglu/q4/q4_linear_swiglu_plan.cpp": (
        ("linear(x, w, gate_up,", "a shape's own Q4 kernels compute BF16 activations"),),
    "src/ops/linear_topk/linear_topk.cpp": (
        ("linear(x, head, logits, LinearPolicy::A16Only,",
         "the best tokens of a head come from BF16 activations, as in its fused kernels"),),
    "src/ops/moe/moe.cpp": (
        ("shared_gate(x, w.shared_gate, gate, arena, s)",
         "the shared expert's single-row projection keeps BF16 activations on all schedules"),),
    "src/ops/wrapper/attn_input_proj.cpp": (
        ("attn_input_proj(x, query_key_weight, gate_value_weight,", PAIR),
        ("generic::run(call, invariant ? LinearPolicy::A16Only :", PAIR),
        ("generic::run(call, LinearPolicy::A16Only, workspace,", PAIR),
        ("generic::run(call, LinearPolicy::A16Only, nullptr,", DRAFTER)),
    "src/ops/wrapper/dynamic_grouped_conv.cpp": (
        ("linear(n, kernel_projection_weight, d, LinearPolicy::A16Only,", CONVOLUTION),
        ("linear(x.view({input_rows, columns}), projection_weight, z, LinearPolicy::A16Only,",
         CONVOLUTION)),
    "src/ops/wrapper/gdn_input_proj.cpp": (
        ("gdn_input_proj(x, qk_weight, value_z_weight,", PAIR),
        ("gdn_input_proj(x_flat, qk_weight, value_z_weight,", PAIR),
        ("gdn_input_proj(x_matrix, qk_weight, value_z_weight,", PAIR),
        ("generic::run(call, LinearPolicy::A16Only,", PAIR)),
    "src/ops/wrapper/linear_add.cpp": (
        ("linear_add(x, w, residual_out, LinearPolicy::A16Only,", OVERLOAD),),
    "src/ops/wrapper/linear_pair.cpp": (
        ("linear(x, first_weight, first_out,", KV_PAIR),
        ("linear(x, second_weight, second_out,", KV_PAIR)),
    "src/ops/wrapper/linear_swiglu.cpp": (
        ("linear_swiglu(x, gate_up_weight, out, LinearPolicy::A16Only,", OVERLOAD),),
}


def blank(text):
    """The text with comments, and the inside of string and character literals, as spaces."""
    def spaces(m):
        s = m[0]
        return re.sub(r"[^\n]", " ", s) if s[0] == "/" else s[0] + " " * (len(s) - 2) + s[-1]
    return re.sub(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])+'", spaces, text,
                  flags=re.S)


def arguments(text, i):
    """The arguments of the call whose bracket opens at text[i]; None where it does not close."""
    depth, out, start = 0, [], i + 1
    for j in range(i, len(text)):
        c = text[j]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                out.append(text[start:j])
                return [" ".join(a.split()) for a in out]
        elif c == "," and depth == 1:
            out.append(text[start:j])
            start = j + 1
    return None


def calls(text):
    """(line, call text, arguments) of every projection call in a file, declarations left out."""
    text = blank(text)
    for m in CALL.finditer(text):
        args = arguments(text, m.end() - 1)
        if args is None or len(args) < 4 or any(PARAMETER.match(a) for a in args):
            continue
        name = m[2] or "generic::run"
        yield text.count("\n", 0, m.start()) + 1, f"{name}({', '.join(args)})", args


def handed_on(args):
    return any(POLICY.search(a) and "LinearPolicy::" not in a for a in args)


def findings(files, allow=None):
    """The calls that need a reason and have none, and the reasons whose call is gone."""
    allow = ALLOW if allow is None else allow
    used, wrong = set(), []
    for path, text in files:
        for line, call, args in calls(text):
            if handed_on(args):
                continue
            entry = next((e for e, _ in allow.get(path, ()) if call.startswith(e)), None)
            if entry is None:
                wrong.append(f"{path}:{line}: {call}\n    hands no policy of its weight on")
            else:
                used.add((path, entry))
    wrong += [f"{path}: ALLOW names a call that is gone: {entry}"
              for path, entries in allow.items() for entry, _ in entries if (path, entry) not in used]
    return wrong


def tree(root):
    names = subprocess.run(["git", "-C", str(root), "ls-files", "src"], capture_output=True, text=True,
                           check=True).stdout.split()
    for name in sorted(n for n in names if Path(n).suffix in SUFFIXES):
        yield name, (root / name).read_text(encoding="utf-8", errors="replace")


def main():
    wrong = findings(tree(ROOT))
    print("\n".join(wrong) if wrong else
          "projection policies: every call hands its weight's on, "
          f"{sum(map(len, ALLOW.values()))} exceptions")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
