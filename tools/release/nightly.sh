#!/usr/bin/env bash
# nightly.sh WORK_DIR: the nightly development build (docs/maintainer/branches.md) on the Linux build
# machine of docs/maintainer/release.md: the head of master, packaged by package.sh for every
# generation, versioned <NEXT>-dev.<YYYYMMDD> (NINFERNO_NEXT, default 0.1.0). It signs nothing and
# publishes nothing: a nightly is never in the update manifest, so install.sh does not install it.
# Testers unpack WORK_DIR/dist/<DATE>/ninferno-linux-x86_64.tar.gz and run its bin/ninferno-serve
# in place. CUDACXX names the pinned CUDA 13.4 nvcc (default /usr/local/cuda-13.4/bin/nvcc, as
# release.md's build machine has it).
# WORK_DIR keeps a clone (src/), the build trees (build/) and the newest NINFERNO_NIGHTLY_KEEP
# builds (default 3) under dist/<DATE>/; dist/<DATE>/nightly.log is the package.sh log.
# Run from cron, e.g. `0 2 * * * /path/to/nightly.sh /srv/ninferno-nightly`.
set -euo pipefail
WORK=${1:?usage: nightly.sh WORK_DIR}
NEXT=${NINFERNO_NEXT:-0.1.0}
KEEP=${NINFERNO_NIGHTLY_KEEP:-3}
[ "$KEEP" -ge 1 ] 2>/dev/null || { echo "nightly.sh: NINFERNO_NIGHTLY_KEEP must be 1 or more" >&2; exit 1; }
export CUDACXX=${CUDACXX:-/usr/local/cuda-13.4/bin/nvcc}
DATE=$(date -u +%Y%m%d)
mkdir -p "$WORK/dist"
WORK=$(cd "$WORK" && pwd)
exec 9> "$WORK/nightly.lock"
flock -n 9 || { echo "nightly.sh: another nightly build runs in $WORK" >&2; exit 1; }

if [ -d "$WORK/src/.git" ]; then
  git -C "$WORK/src" fetch -q origin master
  git -C "$WORK/src" checkout -q -f --detach origin/master
else
  git clone -q --branch master https://github.com/Brontir/NInferno "$WORK/src"
fi
COMMIT=$(git -C "$WORK/src" rev-parse --short=9 HEAD)
OUT=$WORK/dist/$DATE
rm -rf "$OUT"
mkdir -p "$OUT"
echo "nightly $NEXT-dev.$DATE at $COMMIT" > "$OUT/nightly.log"
if (cd "$WORK/src" && NINFERNO_VERSION="$NEXT-dev.$DATE" NINFERNO_PACKAGE_CLEAN=1 \
      NINFERNO_BUILD_ROOT="$WORK/build" bash tools/release/package.sh "$OUT") >> "$OUT/nightly.log" 2>&1; then
  echo "nightly.sh: $NEXT-dev.$DATE ($COMMIT) in $OUT"
else
  echo "nightly.sh: package.sh failed at $COMMIT, see $OUT/nightly.log" >&2
  exit 1
fi
# Keep the newest KEEP builds that produced an archive; a failed day's folder goes with them.
for d in "$WORK"/dist/2*/; do
  if [ -f "$d/ninferno-linux-x86_64.tar.gz" ]; then echo "$d"; else rm -rf "$d"; fi
done | sort | head -n -"$KEEP" | xargs -r -d '\n' rm -rf
