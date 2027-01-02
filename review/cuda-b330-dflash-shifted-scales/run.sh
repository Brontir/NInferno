#!/bin/bash
set -euo pipefail
nvcc -std=c++20 -O3 -arch=sm_"$1" --expt-relaxed-constexpr -lineinfo -o bench n46.cu 1>&2
unset PROBE
./bench "$2" "${3:-9}"
set +e
PROBE=1 ./bench "$2" 1 >/dev/null
rc=$?
echo "baseline with one value scale plane shifted by 4 bytes, rc=$rc" >&2
case "$rc" in 0|2|3) exit 0;; *) exit "$rc";; esac
