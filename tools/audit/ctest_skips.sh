#!/bin/bash
# Cases a ctest run skipped inside passing tests ("207/207" on a card without FP4 or FP8
# MMA is not full coverage). A test that cannot run one of its cases on this build or device prints
# "SKIP <case>: <reason>" and passes; a test skipped whole exits 77 and ctest reports it itself.
# This reads the last run's log and prints the skipped cases by reason, then by test.
#
# A check that ran but could not compare what it guards prints a line with "NOT CHECKED: " in it
# (ninferno_kernel_facts_test under another nvcc than its snapshot's, #1509:
# "KERNEL FACTS NOT CHECKED: build nvcc X, snapshot nvcc Y (sm_NN): resources not compared").
# ctest shows such a test as "***Skipped" inside "100% tests passed", never with its output, and
# LastTest.log even says "Test Passed." for it; so this lists every such line, with its test, and
# exits 1: a gate that runs this after ctest counts those checks as not run, not as passed. A skip
# without that line (a real test with no artifact, a GPU test on a host) is coverage the build or
# machine does not have, counted above, and leaves the exit 0.
#
# A test that lacks the files or packages it compares with prints "NOT PREPARED: " and what is
# missing. It is listed. On a machine that claims to have them, by NINFERNO_TEST_REFERENCES (the
# directory tests/prepare_references.py wrote), it exits 1 as well; elsewhere it is a skip.
#
#   ctest_skips.sh <build dir>
# Exit: 0, 1 a check NOT CHECKED, or NOT PREPARED where that is claimed, 2 no log.
set -u
LOG=${1:-.}/Testing/Temporary/LastTest.log
[ -f "$LOG" ] || { echo "ctest_skips: no $LOG (run ctest first)" >&2; exit 2; }
awk -v claimed="${NINFERNO_TEST_REFERENCES:-}" '
  / Testing: / { test = $NF; next }
  /^SKIP/ {
    reason = $0
    sub(/^SKIP:? */, "", reason)
    if (index(reason, ": ") > 0) reason = substr(reason, index(reason, ": ") + 2)
    total++; by_reason[reason]++; by_test[test]++
  }
  /NOT CHECKED: / { unchecked[++checks] = "  " test ": " $0; unchecked_test[test] = 1 }
  /NOT PREPARED: / { unprepared[++missing] = "  " test ": " $0 }
  END {
    printf "ctest skips: %d cases in %d tests\n", total + 0, length(by_test)
    if (total > 0) {
      print "by reason:"; fflush()
      for (r in by_reason) printf "  %4d  %s\n", by_reason[r], r | "sort -rn"
      close("sort -rn")
      print "by test:"; fflush()
      for (t in by_test) printf "  %4d  %s\n", by_test[t], t | "sort -rn"
      close("sort -rn")
    }
    if (missing > 0) printf "NOT PREPARED: %d tests lacked what they compare with%s:\n", missing, \
      claimed == "" ? "" : ", which " claimed " is said to hold"
    for (i = 1; i <= missing; i++) print unprepared[i]
    if (checks == 0) exit (missing > 0 && claimed != "")
    printf "NOT CHECKED: %d tests ran without comparing what they guard; count them as not run, " \
           "not passed:\n", length(unchecked_test)
    for (i = 1; i <= checks; i++) print unchecked[i]
    exit 1
  }' "$LOG"
