#!/usr/bin/env bash
# nightly.sh WORK_DIR: the nightly development build (docs/maintainer/branches.md) on the Linux build
# machine of docs/maintainer/release.md: the head of master, packaged by package.sh for every
# generation, versioned <NEXT>-dev.<YYYYMMDD> (NINFERNO_NEXT, default 0.1.0). It signs nothing and
# publishes nothing: a nightly is never in the update manifest. Testers install it with
#   NINFERNO_ARCHIVE=WORK_DIR/dist/<DATE>/ninferno-linux-x86_64.tar.gz sh install.sh
# which still checks a signed manifest, so a nightly needs one signed by a key the tester's
# install.sh trusts (a test key in a scratch copy, as release.md's dry runs do).
# WORK_DIR keeps a clone (src/), the build trees (build/) and the newest NINFERNO_NIGHTLY_KEEP
# builds (default 3) under dist/<DATE>/; dist/<DATE>/nightly.log is the package.sh log.
# Run from cron, e.g. `0 2 * * * /path/to/nightly.sh /srv/ninferno-nightly`.
set -euo pipefail
WORK=${1:?usage: nightly.sh WORK_DIR}
NEXT=${NINFERNO_NEXT:-0.1.0}
KEEP=${NINFERNO_NIGHTLY_KEEP:-3}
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
# Keep the newest KEEP builds.
ls -1d "$WORK"/dist/2* 2>/dev/null | sort | head -n -"$KEEP" | xargs -r rm -rf
