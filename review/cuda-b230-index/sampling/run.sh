#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c files.sha256
a=${1%a}
flags=(-std=c++20 -arch=sm_$1 -DNINFERNO_BUILD_ARCH=$a -Iinclude -Isrc -I. --expt-relaxed-constexpr -O3 -lineinfo -Xptxas=-v)
if [[ "$1" != 120a ]]; then flags+=(-DNINFERNO_WITHOUT_NVFP4); fi
nvcc "${flags[@]}" main.cu -o bench >&2
echo candidate,case,seed,pair,before_us,after_us,oracles,before_first,after_first,before_second,after_second,flip,cold
rc=0
for k in mask-normal mask-spec; do ./bench "$2" "${3:-7}" "$k" || rc=1; done
exit "$rc"
