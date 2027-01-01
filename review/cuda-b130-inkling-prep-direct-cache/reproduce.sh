#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
case "$1" in
  stripe) rounds=7; seed=594341 ;;
  direct) rounds=9; seed=594463 ;;
  gains) rounds=11; seed=594519 ;;
  *) exit 2 ;;
esac
out=$(mktemp -d)
echo "Run directory $out" >&2
tar -xzf "kits/$1.tgz" -C "$out"
if [[ $1 == gains ]]; then (cd "$out" && python3 fetch_public.py); fi
if [[ $2 == 120a && "$#" -gt 2 && "$3" == pinned ]]; then
  cp cuda134/{new.sh,pins.json,setup.py} "$out/"
  (cd "$out" && bash new.sh "$2" "$rounds" "$seed")
else
  bash "$out/run.sh" "$2" "$rounds" "$seed"
fi
