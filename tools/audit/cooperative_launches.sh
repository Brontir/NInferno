#!/bin/bash
# Audit of cooperative launches: grids whose CTAs wait for one another.
#
# Such a grid starts once every CTA has a place on the board, and a decode graph's companion
# (src/core/weight_walk.h) keeps its SMs until the graph ends. A grid sized to the whole board and
# the companion wait for each other. launch_cooperative (src/core/cooperative_launch.cuh) refuses a
# grid that is too wide, so every cooperative launch of the engine goes through it.
#
#   cooperative_launches.sh <source root>
set -u
ROOT=${1:-.}
cd "$ROOT" || exit 2
HOME_OF_IT=src/core/cooperative_launch.cuh
WAYS='cudaLaunchAttributeCooperative|cudaLaunchCooperativeKernel|cudaKernelNodeAttributeCooperative'
if ! grep -qE "$WAYS" "$HOME_OF_IT"; then
  echo "cooperative-launch audit: $HOME_OF_IT launches none"
  exit 1
fi
OTHERS=$(grep -rnE "$WAYS" src --include='*.cu' --include='*.cuh' --include='*.cpp' --include='*.h' |
  grep -v "^$HOME_OF_IT:")
if [ -n "$OTHERS" ]; then
  echo "$OTHERS"
  echo "cooperative-launch audit: launch these by launch_cooperative ($HOME_OF_IT)"
  exit 1
fi
echo "cooperative-launch audit: every one through $HOME_OF_IT"
