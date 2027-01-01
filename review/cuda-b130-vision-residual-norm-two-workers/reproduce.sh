#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
case "$1" in
  vision) rounds=7; seed=594197 ;;
  packed) rounds=7; seed=594273 ;;
  narrow) rounds=9; seed=594409 ;;
  rotate) rounds=9; seed=594487 ;;
  bound) rounds=9; seed=594607 ;;
  aligned) rounds=9; seed=594673 ;;
  *) exit 2 ;;
esac
out=$(mktemp -d)
echo "Run directory $out" >&2
tar -xzf "kits/$1.tgz" -C "$out"
if [[ $2 == 120a && "$#" -gt 2 && "$3" == pinned ]]; then
  cp cuda134/{new.sh,pins.json,setup.py} "$out/"
  (cd "$out" && bash new.sh "$2" "$rounds" "$seed")
else
  bash "$out/run.sh" "$2" "$rounds" "$seed"
fi
