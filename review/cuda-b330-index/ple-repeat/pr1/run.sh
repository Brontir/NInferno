set -eu
nvcc -std=c++20 -O3 -arch=sm_"$1" --expt-relaxed-constexpr -I.  main.cu -o bench >&2
./bench "$2" "$3"
