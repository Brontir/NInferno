#!/usr/bin/env bash
# github_release.sh VERSION DIST_DIR [--publish]: the GitHub release of a version the release
# server already serves (server/publish.sh), as a draft unless --publish.
#
# The README sends Windows users to the GitHub release for NInferno-Setup.exe; the Windows zip and
# the WSL root file system it installs are there too. The files come from DIST_DIR, the directory
# publish.sh published, and each must match both its .sha256 and the SHA-256 the signed manifest
# (DIST_DIR/latest.json) gives for it, so GitHub carries the bytes the release server does. The tag
# v<VERSION> must already be on origin (gh --verify-tag), the notes are
# docs/release-notes/v<VERSION>.md, and a version with a pre-release label (0.2.0-rc1) is marked a
# pre-release. A release that is already there is never changed: a fix is a new version.
#
# The manifest's signature is checked against tools/release/signing.pub.pem first, as every
# installer checks it. Needs gh (signed in, with write access to the repository), git, openssl
# and python3.
set -euo pipefail
usage="usage: github_release.sh VERSION DIST_DIR [--publish]"
VERSION=${1:?$usage}
DIST=${2:?$usage}
PUBLISH=no
case ${3:-} in
  --publish) PUBLISH=yes ;;
  '') ;;
  *) echo "github_release.sh: unknown argument $3 ($usage)" >&2; exit 1 ;;
esac
[ $# -le 3 ] || { echo "github_release.sh: $usage" >&2; exit 1; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
die() { echo "github_release.sh: $*" >&2; exit 1; }

printf '%s' "$VERSION" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$' ||
  die "$VERSION is not a release version (0.1.0, 0.1.0-rc1)"
TAG=v$VERSION
FILES=(NInferno-Setup.exe ninferno-windows-x86_64.zip ninferno-wsl-rootfs.tar.gz)
NOTES=$ROOT/docs/release-notes/$TAG.md
[ -f "$NOTES" ] || die "no release notes $NOTES"
[ -f "$DIST/latest.json" ] || die "no $DIST/latest.json: give the directory publish.sh published"
DIST=$(cd "$DIST" && pwd)
# The manifest counts only with the release key's signature, as for every installer.
[ -f "$DIST/latest.json.sig" ] || die "no $DIST/latest.json.sig: sign latest.json first (sign.sh)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base64 -d "$DIST/latest.json.sig" > "$tmp/sig.der" 2> /dev/null &&
  openssl dgst -sha256 -verify "$ROOT/tools/release/signing.pub.pem" -signature "$tmp/sig.der" \
    "$DIST/latest.json" > /dev/null 2>&1 || die "$DIST/latest.json is not signed by the release key"
for f in "${FILES[@]}"; do
  [ -f "$DIST/$f" ] && [ -f "$DIST/$f.sha256" ] || die "$DIST has no $f with its .sha256"
  have=$(sha256sum "$DIST/$f" | cut -d' ' -f1)
  [ "$have" = "$(cut -d' ' -f1 "$DIST/$f.sha256")" ] || die "$f does not match its .sha256"
  signed=$(python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["assets"].get(sys.argv[2], {}).get("sha256", ""))' \
    "$DIST/latest.json" "$f")
  [ "$have" = "$signed" ] || die "$f is not the file latest.json names (SHA-256 ${signed:-missing})"
done
manifest=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["version"])' "$DIST/latest.json")
[ "$manifest" = "$VERSION" ] || die "$DIST/latest.json is the manifest of $manifest, not $VERSION"
git -C "$ROOT" ls-remote --exit-code --tags origin "refs/tags/$TAG" > /dev/null ||
  die "the tag $TAG is not on origin: push it first (git push origin $TAG)"
# gh finds the repository from the checkout it runs in.
cd "$ROOT"
if view=$(gh release view "$TAG" 2>&1); then
  die "the GitHub release $TAG already exists; a published release is not changed (a fix is a new version)"
fi
case $view in
  *"release not found"*) ;;
  *) die "cannot ask GitHub whether $TAG has a release: $view" ;;
esac

# GitHub refuses a release asset of 2 GiB or more (HTTP 422; 0.1.0-beta.1's Windows zip is 2.2 GB):
# such a file stays on the release server only, and the release's notes link it there, beside the
# Linux archive, which is never uploaded here. Each link is the URL the signed manifest gives, so
# the notes name only what the release key signed. The manifest and its signature are attached:
# the server's latest.json names the newest version, this copy stays this version's.
LIMIT=2147483648
asset_url() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["assets"].get(sys.argv[2], {}).get("url", ""))'     "$DIST/latest.json" "$1"
}
body=$tmp/notes.md
cp "$NOTES" "$body"
server_only=("ninferno-linux-x86_64.tar.gz")
upload=()
for f in "${FILES[@]}"; do
  if [ "$(wc -c < "$DIST/$f")" -ge "$LIMIT" ]; then server_only+=("$f"); else upload+=("$f"); fi
done
{
  cat << 'MD'

## Downloads

- Windows: `NInferno-Setup.exe` below installs the native Windows engine. Where a card has no native engine, or with `NINFERNO_FORCE_WSL=1`, it runs the Linux engine in a WSL 2 distribution of its own (`ninferno-wsl-rootfs.tar.gz`).
- Linux: `curl -fsSL https://raw.githubusercontent.com/Brontir/NInferno/master/tools/release/install.sh | sh` (see the README).
- Served from the release server only:
MD
  for f in "${server_only[@]}"; do
    url=$(asset_url "$f")
    [ -n "$url" ] || die "latest.json does not name $f, which the notes would link"
    size=$(wc -c < "$DIST/$f" 2> /dev/null || echo 0)
    note=""
    [ "$size" -ge "$LIMIT" ] && [ "$f" != ninferno-linux-x86_64.tar.gz ] && note=" (over GitHub's 2 GiB file limit)"
    printf -- '  - [%s](%s) ([.sha256](%s.sha256))%s\n' "$f" "$url" "$url" "$note"
  done
  cat << 'MD'

Every file's SHA-256 is in this version's signed manifest, `latest.json` with `latest.json.sig` (attached below), which the installers check against the release key.
MD
} >> "$body"

args=(release create "$TAG" --verify-tag --title "NInferno $VERSION" --notes-file "$body")
[ "$PUBLISH" = yes ] || args+=(--draft)
case $VERSION in *-*) args+=(--prerelease) ;; esac
for f in "${upload[@]}"; do args+=("$DIST/$f" "$DIST/$f.sha256"); done
args+=("$DIST/latest.json" "$DIST/latest.json.sig")
gh "${args[@]}"
if [ "$PUBLISH" = yes ]; then
  echo "published the GitHub release $TAG"
else
  echo "made the draft GitHub release $TAG: check it, then publish it (gh release edit $TAG --draft=false)"
fi
