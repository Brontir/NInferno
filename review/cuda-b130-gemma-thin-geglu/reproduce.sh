#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
case "$1" in
  test) rounds=7; seed=593869 ;;
  sync) rounds=7; seed=593869 ;;
  hold) rounds=9; seed=593929 ;;
  rotate) rounds=9; seed=593947 ;;
  mixed) rounds=9; seed=593971 ;;
  held) rounds=11; seed=594031; set -- mixed "$2" "${3:-}" ;;
  chat) rounds=11; seed=594073 ;;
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
