#!/usr/bin/env bash
# The largest stack frame among the kernels of each artifact's plan on the CUDA device, against the
# frame the plan keeps for every thread of the card (plan_frame_bytes in
# src/runtime/engine/plan_ladder.h). Decision 185 has its output for an RTX 2080 Ti.
#
#   tools/audit/plan_frames.sh TEST ARTIFACT...
#
# TEST: ninferno_engine_warm_up_real_test of a build for this card. An ARTIFACT may carry the
# test's settings after an @: model.ninferno@mtp:3 (NINFERNO_TEST_SPEC), and after a second one the
# MiB of an expert cache: moe.ninferno@@4096 (NINFERNO_TEST_EXPERT_CACHE). Exit 1 where a kernel
# asks for more than the plan keeps, or a start fails.
set -u
[ $# -ge 2 ] || { sed -n '2,15p' "$0" >&2; exit 2; }
test=$1
shift
status=0
for entry in "$@"; do
  IFS='@' read -r artifact spec cache <<< "$entry"
  out=$(env NINFERNO_TEST_ARTIFACT="$artifact" ${spec:+NINFERNO_TEST_SPEC="$spec"} \
    ${cache:+NINFERNO_TEST_EXPERT_CACHE="$cache"} "$test" 2>&1) || status=1
  frame=$(grep -oE 'stack limit [0-9]+ -> [0-9]+ B of [0-9]+ planned' <<< "$out")
  printf '%-64s %-10s %s\n' "$(basename "$artifact" .ninferno)" "${spec:--}" \
    "${frame:-$(grep -m 1 'FAIL' <<< "$out")}"
done
exit "$status"
