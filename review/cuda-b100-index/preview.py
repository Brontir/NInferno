"""Build the proposed source diff without touching a checkout or its index."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
info = json.loads((root / 'snapshot.json').read_text('utf-8'))
base = info['base']
local = os.environ.copy()


def git(*args, data=None):
    run = subprocess.run(['git', *args], input=data, capture_output=True, env=local)
    if run.returncode:
        raise SystemExit('git ' + args[0] + ' failed. Check the pinned objects.\n' +
                         run.stderr.decode(errors='replace')[-1000:])
    return run.stdout


def main():
    scratch = Path(local['GIT_INDEX_FILE']).parent
    original = Path(git('rev-parse', '--git-path', 'objects').decode().strip()).resolve()
    scratch_objects = scratch / 'objects'
    scratch_objects.mkdir()
    prior = local.get('GIT_ALTERNATE_OBJECT_DIRECTORIES')
    local['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = os.pathsep.join(
        v for v in [str(original), prior] if v)
    local['GIT_OBJECT_DIRECTORY'] = str(scratch_objects)
    git('read-tree', base)
    excluded = [':(exclude)' + p for p in info['handled_together']]
    for item in info['open']:
        before, head = item['from'], item['head']
        patch = git('diff', '--no-ext-diff', '--no-textconv', '--full-index', '--binary',
                    before, head, '--', '.', ':(exclude)docs', *excluded)
        if not patch:
            raise SystemExit('No source change for ' + str(item['pr']))
        git('apply', '--cached', '--3way', '-', data=patch)
    patch = gzip.decompress((root / 'together.patch.gz').read_bytes())
    if hashlib.sha256(patch).hexdigest() != info['sha256']:
        raise SystemExit('The shared-file patch does not match the snapshot')
    git('apply', '--cached', '--whitespace=error-all', '-', data=patch)
    tree = git('write-tree').decode().strip()
    if tree != info['tree']:
        raise SystemExit('Unexpected tree ' + tree)
    git('diff', '--check', base, tree)
    print('Verified', len(info['open']), 'drafts in tree', tree, file=sys.stderr)
    sys.stdout.buffer.write(git('diff', '--no-ext-diff', '--no-textconv', '--full-index', '--binary', base, tree))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        local['GIT_INDEX_FILE'] = str(Path(temp) / 'index')
        main()
