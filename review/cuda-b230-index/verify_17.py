"""Verify the combined Git tree using a temporary index and object directory.

Run from anywhere. Pass an existing full NInferno checkout with the objects
listed in summary.csv. This script makes no network requests and never
checks out, commits, merges or publishes changes.
"""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASE = "09c65fda636638937e784fccb1ca8e9cc5f32faa"
EXPECTED_TREE = "601c50b300e7575ff0ab98f7cebdb62b4ac6f709"


def verify(repo, rows, tmp):
    env = os.environ.copy()

    def git(*args, data=None):
        return subprocess.run(
            ["git", *args], input=data, stdout=subprocess.PIPE,
            cwd=repo, env=env, check=True,
        ).stdout

    def rev(*args):
        return git(*args).decode().strip()

    objects = Path(rev("rev-parse", "--path-format=absolute", "--git-path", "objects"))
    if not objects.is_dir() or os.pathsep in str(objects):
        raise SystemExit("Use a standard Git object directory.")
    alternates = [str(objects)]
    if env.get("GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        alternates.append(env["GIT_ALTERNATE_OBJECT_DIRECTORIES"])
    (tmp / "objects").mkdir()
    env.update(
        GIT_INDEX_FILE=str(tmp / "index"),
        GIT_OBJECT_DIRECTORY=str(tmp / "objects"),
        GIT_ALTERNATE_OBJECT_DIRECTORIES=os.pathsep.join(alternates),
        GIT_NO_LAZY_FETCH="1",
    )
    git("read-tree", BASE)
    for row in rows:
        number, head = row["pr"], row["head"]
        if len(head) != 40 or any(c not in "0123456789abcdef" for c in head):
            raise ValueError(f"Invalid commit for PR #{number}")
        parent = rev("merge-base", BASE, head)
        patch = git("diff", "--no-ext-diff", "--no-textconv", "--full-index",
                    "--binary", "--src-prefix=a/", "--dst-prefix=b/", parent, head)
        print(f"#{number} {head[:10]}", flush=True)
        git("apply", "--cached", "--3way", "--whitespace=error", "-", data=patch)
    git("diff", "--cached", "--check", BASE)
    tree = rev("write-tree")
    if tree != EXPECTED_TREE:
        raise SystemExit(f"Unexpected tree {tree}, expected {EXPECTED_TREE}")
    print(f"OK {len(rows)} drafts at {BASE} produced {tree}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python verify_tree.py /path/to/checkout")
    with Path(__file__).with_name("summary.csv").open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    rows = [r for r in rows if int(r["pr"]) >= 2818]
    if len(rows) != 17 or len({int(r["pr"]) for r in rows}) != 17:
        raise SystemExit("Expected 17 distinct drafts")
    with tempfile.TemporaryDirectory() as temp:
        verify(Path(sys.argv[1]).resolve(), rows, Path(temp))
