#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
arch=$1
digits=$(echo "$arch" | sed 's/[^0-9]//g')
cxx=${CXX:-g++}
"$cxx" -std=c++17 -DNINFERNO_BUILD_ARCH=$digits route.cpp -o fixed
./fixed >&2
if (( digits < 80 )); then
  "$cxx" -std=c++17 -DNINFERNO_BUILD_ARCH=$digits -DNEGATIVE route.cpp -o before
  if ./before >&2; then echo "negative control did not detect the old dispatch" >&2; exit 7; fi
fi
nvcc -std=c++20 -arch=sm_"$arch" -O3 -I. --expt-relaxed-constexpr -DNINFERNO_BUILD_ARCH=$digits dispatch.cu -o guard
./guard "$2"
