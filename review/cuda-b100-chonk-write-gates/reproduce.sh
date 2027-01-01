#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
case "$1" in
  test)  rounds=9;  seed=592979 ;;
  proof) rounds=11; seed=593003 ;;
  *) exit 2 ;;
esac
out=$(mktemp -d)
echo "Run directory $out" >&2
tar -xzf "kits/$1.tgz" -C "$out"
if [[ $1 == proof ]]; then
  python3 "$out/fetch_public.py"
  python3 check_weights.py "$out"
fi
if [[ $2 == 120a && "$#" -gt 2 && "$3" == pinned ]]; then
  cp cuda134/{new.sh,pins.json,setup.py} "$out/"
  (cd "$out" && bash new.sh "$2" "$rounds" "$seed")
else
  bash "$out/run.sh" "$2" "$rounds" "$seed"
fi
