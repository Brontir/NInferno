#!/usr/bin/env bash
# Fails when decision code can read a clock, the monitor, the environment or the free Device
# memory. Observations (timings, step latencies, NVML clocks, temperature, power) may be logged and
# exported, never fed back into a decision (docs/maintainer/deterministic-decisions.md, principle
# 3); no environment variable decides (an option does, hashed in the fingerprint); the free memory
# is read once, by the plan ladder's selection in runtime/engine/model_instance.cpp, which is not
# listed. The files below choose routes, depth, speculation, admission, placement and cache plans;
# they may not include a clock or timing header nor name a clock, a timer, a clock read, an
# environment read or a free-memory query outside comments. `allowed` names the one environment
# read a listed file keeps: a lab dump that decides nothing.
#
# The monitor side of planning is context_cache/planning_stopwatch.h (not listed). Its one user is
# context_cache/resource_manager.h, which may include it and nothing else of the monitor: it
# stamps a plan's wall-time diagnostics after the planner returns.
#
# The check reads each listed file's own text, not what its includes pull in: the Qwen3.5 planning
# files reach program_impl.h, whose CUDA event timers time rounds for telemetry. Decision code
# outside the list that still reads a timing is a known gap of the page above:
# models/qwen3_5/program/round_pacing.h and decode.cpp (the decode wait, the 30 s draft-arrival
# deadline) and ops/kernel/sampling_device.cuh (the mask-release wait bound). The mask fill order
# and constrained DFlash drafting follow the declared mask times of runtime/contract/token_mask.h,
# listed below; structured/request_constraint.cpp times its mask rows for telemetry only.
#
# Every entry must name at least one file: a pattern that matches nothing fails, so a renamed or
# moved decision file cannot drop out of the check unseen. A self-test of planted violations runs
# first.
#
# Usage: tools/audit/decision_inputs.sh
# Exit:  0 clean; 1 offenders listed.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"

# One entry per decision file or per directory pattern (relative to the repository root).
decision_patterns=(
  src/core/host_cpu_quota.h
  src/core/arch_requires.h
  src/ops/generic/format_requires.h
  src/core/machine_facts.cpp
  src/core/isa_facts.cpp
  src/core/sm_rate_facts.cpp
  src/runtime/engine/plan_ladder.cpp
  src/runtime/engine/plan_ladder.h
  src/ops/generic/generic_gemm.cpp
  src/ops/generic/generic_gemm.h
  src/ops/generic/generic_i8_schedules.h
  src/ops/generic/generic_routes.cpp
  src/ops/generic/generic_schedule_tables.h
  src/ops/generic/generic_select.cpp
  src/ops/generic/generic_select_detail.h
  src/ops/generic/generic_cost.cpp
  src/ops/generic/relative_selector.cpp
  src/ops/generic/route_duel.cpp
  src/ops/generic/route_duel.h
  src/ops/generic/relative_score.cpp
  src/ops/generic/shortlist.cpp
  src/ops/generic/generic_gates.cpp
  src/ops/generic/generic_resolve.cpp
  src/ops/generic/generic_rmma_decoders.h
  src/ops/generic/generic_rmma_describe.cpp
  src/ops/generic/generic_shared_bytes.h
  src/ops/generic/generic_fp8_block.cpp
  src/ops/generic/generic_ring.cpp
  src/ops/generic/generic_ring_shape.h
  src/ops/generic/generic_workspace.cpp
  src/ops/generic/ggml_mmq_host.cpp
  src/ops/generic/generic_ggml_host.cpp
  src/ops/generic/selector_facts_host.cpp
  src/ops/generic/generic_facts_sink.cpp
  src/ops/moe/moe_plan.cpp
  src/ops/moe/moe_regime_rules.h
  src/ops/generic/generic_variant_rules.h
  src/ops/generic/generic_ggml.cpp
  src/ops/generic/generic_ggml_internal.h
  src/ops/generic/generic_select_internal.h
  src/ops/softmax_attention/common/causal_partition.h
  src/runtime/engine/admission_policy.cpp
  src/runtime/engine/admission_policy.h
  src/runtime/engine/decision_fingerprint.cpp
  src/runtime/engine/decision_fingerprint.h
  src/runtime/engine/generation_budget.h
  src/runtime/engine/interleave_cost.h
  src/runtime/engine/kv_capacity.cpp
  src/runtime/engine/kv_capacity.h
  src/runtime/engine/plan_dry_run.cpp
  src/runtime/engine/plan_dry_run.h
  src/runtime/engine/quant_rule.cpp
  src/runtime/engine/quant_rule.h
  src/product/plan/plan_quants.cpp
  src/product/plan/plan_quants.h
  src/product/plan/plan_speculation.cpp
  src/product/plan/plan_speculation.h
  src/runtime/engine/scheduler.h
  src/runtime/engine/warmup_widths.cpp
  src/runtime/engine/warmup_widths.h
  src/runtime/contract/token_mask.h
  'src/runtime/engine/context_cache/*.h'
  'src/runtime/engine/context_cache/*.cpp'
  'src/models/qwen3_5/program/planning/*.h'
  'src/models/qwen3_5/program/planning/*.cpp'
  src/ops/prefill_routes.cpp
  src/ops/route_table.cpp
  src/runtime/engine/process_options_lease.h
  src/product/engine_flags.h
  src/product/choice/choice.cpp
  src/product/choice/choice.h
  src/product/choice/choice_constants.h
  src/product/plan/plan_choice.cpp
  src/product/plan/plan_choice.h
  src/ops/generic/route_table.h
  src/ops/wrapper/candidate_selector.cpp
  src/ops/candidate_selector/bf16/candidate_selector_path_plan.cpp
  src/ops/candidate_selector/bf16/candidate_selector_path_plan.h
  'src/ops/common/*route*.h'
  'src/ops/linear/*/*_dispatch.cpp'
  'src/ops/linear/*/*_policy.h'
  src/ops/softmax_attention/dense/causal_cache/plan_rules.h
  'src/ops/softmax_attention/dense/causal_cache/*/*_policy.h'
  'src/ops/sparse_moe/*/*_plan.cpp'
  'src/spec/*.h'
  'src/spec/*.cpp'
)
monitor_file=src/runtime/engine/context_cache/planning_stopwatch.h
monitor_user=src/runtime/engine/context_cache/resource_manager.h

# Clock and monitor headers, matched at the end of any include path; then clock types and reads
# (std::chrono clocks, the Program's Clock alias, CUDA events, the engine's timing helpers, POSIX,
# Win32 and device clocks) and NVML.
clock_headers='chrono|ctime|time\.h|sys/time\.h|core/clock\.h|core/startup\.h|core/tune_timer\.h'
clock_headers+='|runtime/contract/timing\.h|qwen3_5/program/context_clock\.h|ui/gpu_stats\.h|nvml\.h'
monitor_header='context_cache/planning_stopwatch\.h'
include_of() { printf '#include[[:space:]]*[<"]([^">]*/)?(%s)[>"]' "$1"; }
names='steady_clock|system_clock|high_resolution_clock|Clock::now|CudaEventTimer'
names+='|cudaEventElapsedTime|elapsed_ms\(|elapsed_ns\(|seconds_since|utc_now|clock_gettime'
names+='|QueryPerformanceCounter|GetTickCount|timeGetTime|globaltimer|clock64|(^|[^_[:alnum:]])clock\('
names+='|nvml[A-Z]'
# Environment reads (the C library, Win32 and the project's sys::env accessor) and free-memory
# queries.
names+='|(^|[^_[:alnum:]])(secure_)?getenv\(|_wgetenv|_w?dupenv_s|GetEnvironmentVariable'
names+='|sys::env\(|cudaMemGetInfo'
names+='|cuMemGetInfo'
forbidden="$(include_of "$clock_headers|$monitor_header")|$names"
forbidden_for_monitor_user="$(include_of "$clock_headers")|$names"
# "file|text" pairs: a hit in that file whose line holds that text is not an offence.
allowed=(
  'src/ops/generic/generic_gemm.cpp|getenv("NINFERNO_ROUTE_RECORD")' # the problems reached, a dump
  'src/ops/generic/generic_gemm.cpp|getenv("NINFERNO_PROJECTION_RECORD")' # the routes taken, a dump
)

# The file's code lines as "line:text": `//` comment lines and the lines of /* */ blocks are left
# out (a comment may name what the monitor measures); every other line is read, whatever it
# starts with.
code_lines() {
  awk '
    {
      line = $0
      if (in_block) {
        end = index(line, "*/")
        if (end == 0) { next }
        line = substr(line, end + 2)
        in_block = 0
      }
      while ((start = index(line, "/*")) > 0) {
        rest = substr(line, start + 2)
        end = index(rest, "*/")
        if (end == 0) { line = substr(line, 1, start - 1); in_block = 1; break }
        line = substr(line, 1, start - 1) substr(rest, end + 2)
      }
      if (line ~ /^[[:space:]]*\/\//) { next }
      print NR ":" line
    }' "$1"
}

# Whether `file`'s hit `line` is an allowed exception.
is_allowed() {
  local file=$1 line=$2 entry
  for entry in "${allowed[@]}"; do
    [[ $file == "${entry%%|*}" && $line == *"${entry#*|}"* ]] && return 0
  done
  return 1
}

# Prints the offending lines of `file` against `pattern`; returns 1 when there are any.
check_file() {
  local file=$1 pattern=$2 hits found=0
  if hits=$(code_lines "$file" | grep -E "$pattern"); then
    while IFS= read -r hit; do
      is_allowed "$file" "$hit" && continue
      echo "$file:$hit"
      found=1
    done <<< "$hits"
  fi
  return $found
}

# Self-test: planted violations are caught, comments and clean code are not.
self_test() {
  local dir
  dir=$(mktemp -d)
  trap 'rm -rf "$dir"' RETURN
  printf '%s\n' '    *out = Clock::now();' > "$dir/deref.h"
  printf '%s\n' '#include "runtime/engine/context_cache/planning_stopwatch.h"' > "$dir/monitor.h"
  printf '%s\n' '#include "src/models/qwen3_5/program/context_clock.h"' > "$dir/clock.h"
  printf '%s\n' 'auto t = clock();' > "$dir/libc.h"
  printf '%s\n' '/* a block' ' * that names steady_clock' ' */ auto x = 1;' 'auto y = GetTickCount();' \
    > "$dir/after_block.h"
  printf '%s\n' '// Clock::now() in a comment' '/* steady_clock */ int a = 0;' '#include <cstdint>' \
    'std::uint64_t clocks = 0; // a word, not a read' '#include "runtime/contract/execution_timing.h"' \
    '// getenv("X") and cudaMemGetInfo in a comment' 'bool regetenv(int);' > "$dir/clean.h"
  printf '%s\n' '    const char* knob = std::getenv("NINFERNO_KNOB");' > "$dir/env.h"
  printf '%s\n' '    const std::string dir = sys::env("NINFERNO_ROUTE_DIR");' > "$dir/sysenv.h"
  printf '%s\n' '    const wchar_t* home = _wgetenv(L"HF_HOME");' > "$dir/wenv.h"
  printf '%s\n' '    cudaMemGetInfo(&free_bytes, &total_bytes);' > "$dir/memory.h"
  # An allowed read is allowed in its own file only.
  printf '%s\n' '    static const char* path = std::getenv("NINFERNO_ROUTE_RECORD");' > "$dir/dump.h"
  local planted
  for planted in deref monitor clock libc after_block env sysenv wenv memory dump; do
    if check_file "$dir/$planted.h" "$forbidden" > /dev/null; then
      echo "self-test: a planted violation passed ($planted)"
      return 1
    fi
  done
  if ! check_file "$dir/clean.h" "$forbidden"; then
    echo "self-test: clean code was flagged"
    return 1
  fi
  if ! check_file "$dir/monitor.h" "$forbidden_for_monitor_user" > /dev/null; then
    echo "self-test: the monitor's own user may not include the stopwatch"
    return 1
  fi
}

self_test

bad=0
decision_files=()
for pattern in "${decision_patterns[@]}"; do
  # shellcheck disable=SC2206 # the pattern is expanded here on purpose
  matches=($pattern)
  if [[ ${#matches[@]} -eq 0 || ! -e ${matches[0]} ]]; then
    echo "decision entry names no file: $pattern"
    bad=1
    continue
  fi
  for file in "${matches[@]}"; do
    [[ $file == "$monitor_file" ]] || decision_files+=("$file")
  done
done

for file in "${decision_files[@]}"; do
  pattern=$forbidden
  [[ $file == "$monitor_user" ]] && pattern=$forbidden_for_monitor_user
  check_file "$file" "$pattern" || bad=1
done
if [[ $bad -ne 0 ]]; then
  echo "decision code reads a clock, the monitor, the environment or the free memory (deterministic-decisions.md, principle 3)"
  exit 1
fi
echo "${#decision_files[@]} decision files read no clock, environment or free memory"
