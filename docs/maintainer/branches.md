# Branches, tags and builds

Three kinds of build come out of this repository: releases, release candidates or betas, and
nightly development builds. Each has its own place:

| what | branch or tag | who gets it |
|---|---|---|
| development | `master` | every pull request merges here; the nightly build is made from it |
| a release | tag `v<VERSION>` (`v0.1.0`, `v0.1.0-beta.1`, `v0.2.0-rc1`) | the installers and the update check |
| the released code | `main` (made at the first release) | what a visitor sees first on GitHub, once it is the default branch |
| a fix to a release | `release/<MAJOR.MINOR>` (made only when needed) | the next patch release |

## `master`: development

- Every pull request targets `master` (`gh pr create --base master`). Once `main` is the GitHub
  default branch, the base has to be named.
- `master` stays green: a change is merged only after its checks pass ([CONTRIBUTING](../../CONTRIBUTING.md)).
- The nightly build, `tools/release/nightly.sh`, packages the head of `master` with
  `tools/release/package.sh` on the Linux build machine of [release.md](release.md). It is versioned `<NEXT>-dev.<YYYYMMDD>` (for example
  `0.1.0-dev.20261202`) and is not published to the update manifest: a nightly must never reach a
  user of a release through `ninferno-update`. Testers unpack the archive and run its
  `bin/ninferno-serve` (or `bin/ninferno-ui`) in place: `install.sh` installs only an archive the
  signed release manifest names, which a nightly never is. A nightly's version (`dev`) sorts above
  the alpha and beta pre-releases of the same number and below its rc ones
  (`0.1.0-beta.2 < 0.1.0-dev.D < 0.1.0-rc1`), so its update check offers an rc but not a beta;
  testers go back to a release with the installer.

## `main`: the released code

- `main` only moves at a release, and only forward: once the tag is pushed,
  `git push origin v<VERSION>^{commit}:refs/heads/main`. Nobody commits to it directly.
- It is meant to be the GitHub default branch, so the README a visitor reads matches the release
  they can download. Until `main` exists, `master` is the default and the README's install one-liner
  reads `install.sh` from `master` (it installs only what the signed release manifest names, so it
  installs the newest release either way).
- Making it so, once, at the first release: push `main` (above), then
  `gh repo edit Brontir/NInferno --default-branch main`, and point the one-liner in README.md,
  `tools/release/install.sh`'s header and the release notes at `.../NInferno/main/tools/release/install.sh`.

## Versions and labels

- `X.Y.Z` is a release. A label marks a pre-release: `0.1.0-beta.1`, `0.1.0-rc1`. Both installers
  and `ninferno-update` sort a pre-release below its release (`0.1.0-beta.1 < 0.1.0-rc1 < 0.1.0`),
  so a beta user is offered the release when it ships.
- A GitHub release with a label is marked a pre-release (`github_release.sh`). GitHub's
  `releases/latest` link skips pre-releases, so the README links to the releases page, not to
  `releases/latest/download/...`, while the newest version is a pre-release.
- The update manifest on the release server serves releases and pre-releases alike; nightly builds
  are never in it.

## Fixing a release

When a release needs a fix that `master` cannot ship yet:

1. `git switch -c release/0.1 v0.1.0` and push it.
2. Fix it there through a pull request against `release/0.1`, with the same checks as on `master`.
3. Tag `v0.1.1` on `release/0.1`, build and publish it as any release ([release.md](release.md)),
   and move `main` to it.
4. Merge `release/0.1` into `master` (a merge, not a cherry-pick): the tagged fix must stay in
   `master`'s history, or the next release's tag is not a descendant of `main` and `main` cannot
   move forward to it.
