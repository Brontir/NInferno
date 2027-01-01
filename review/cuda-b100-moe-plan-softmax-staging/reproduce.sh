#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
case "$1" in
  pilot) rounds=9; seed=593159 ;;
  rank) rounds=9; seed=593177 ;;
  mixed) rounds=9; seed=593189 ;;
  nostep) rounds=11; seed=593243 ;;
  adapt) rounds=11; seed=593227 ;;
  proof) rounds=11; seed=593207 ;;
  *) exit 2 ;;
esac
out=$(mktemp -d)
echo "Run directory $out" >&2
tar -xzf "kits/$1.tgz" -C "$out"
if [[ -f "$out/fetch_public.py" ]]; then
  python3 "$out/fetch_public.py"
  python3 check_weights.py "$1" "$out"
fi
if [[ $2 == 120a && "$#" -gt 2 && "$3" == pinned ]]; then
  cp cuda134/{new.sh,pins.json,setup.py} "$out/"
  (cd "$out" && bash new.sh "$2" "$rounds" "$seed")
else
  bash "$out/run.sh" "$2" "$rounds" "$seed"
fi
