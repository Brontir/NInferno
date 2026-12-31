#!/bin/bash
# Audit of the code that asks whether its stream is being captured.
#
# The kernel warm-up finds a prompt's kernels in a capture of the prompt's work that never runs
# (core/kernel_recording.h). Code that launches other kernels under a capture than outside one would
# hide the prompt's own from it, and the first prompt would load them after the free memory was
# measured. So every file that asks is listed here with what the warm-up's recording meets there. A
# changed count, or a file that is not listed, fails.
#
#   capture_branches.sh <source root>
set -u
cd "${1:-.}" || exit 2
# file|expected count|what a recording meets there
ALLOW=$(cat <<'LIST'
src/core/decode_graph.cpp|2|the graph a part of a round goes into and the kernel an urgent launch raises (a call for each form of CUDA 12 and 13): asked in a definition's own capture alone
src/core/paged_kv_cache.cpp|2|the host's fences of an execution row: no kernel; the row's copy is the same
src/models/common/layer_dump.h|1|the debug layer dump, off in a server
src/models/qwen3_5/execution/qwen4_engram.cpp|1|how the copy's event is recorded: no kernel
src/ops/generic/generic_tune.cpp|1|the dense tuner, which times calls that run: with --dense-tune the warm-up's prompts run
src/ops/generic/route_duel_run.cpp|1|the recorder of a round's dense calls, which passes the warm-up's recordings by
src/ops/moe/moe.cpp|1|prestaging the next layer's experts: a recording takes it as a call that runs does
LIST
)
found=$(grep -rnE 'cudaStream(IsCapturing|GetCaptureInfo)\(' src --include=*.cpp --include=*.cu --include=*.h \
          --include=*.cuh | cut -d: -f1 | sort | uniq -c | awk '{print $2"|"$1}')
listed=$(echo "$ALLOW" | cut -d'|' -f1,2 | sort)
if [ "$found" != "$listed" ]; then
  echo "capture branches: not as reviewed (< src, > the list):"; diff <(echo "$found") <(echo "$listed")
  exit 1
fi
echo "capture branches: $(echo "$found" | wc -l) files, all reviewed"
