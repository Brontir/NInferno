"""Frozen transfer hints for shapecheck. No target prices are read.

sources = load("shiprank.db")
extra = recommend(board, key, legal, evidence, relative, sources, repo)

Use on active Speed rows only. A hint is one additional candidate to measure,
never an instruction to run it without calibration. Return None if unsupported.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import statistics
from typing import NamedTuple
import shapecheck as sc

VERSION = 1
SCALE = 100_000_000  # fixed point log(price / min price) within one donor shape
LIMIT = 8 << 20


class _Source(NamedTuple):
    sms: int
    pci: str
    repo: str
    n: int
    k: int
    penalties: dict[str, int]


def _token(kind, value):
    # Exclusion fingerprints only. This is data minimization, not encryption.
    return hashlib.sha256(f'shiprank:{kind}:{value}'.encode()).hexdigest()[:20]


def _repo(name):
    if not isinstance(name, str):
        raise ValueError('missing HF repository')
    name = name.strip().rstrip('/').casefold().removeprefix('https://huggingface.co/')
    if not name or any(ch.isspace() for ch in name) or '/' not in name or name.count('/') != 1:
        raise ValueError('expected HF owner/repo')
    if not all(name.split('/')):
        raise ValueError('empty HF name')
    return _token('repo', name)


def _pci(value):
    if isinstance(value, str):
        value = int(value, 16 if value.lower().startswith('0x') else 10)
    if type(value) is not int or value <= 0:
        raise ValueError('invalid PCI id')
    return _token('pci', value)


def _valid(ok):
    if not ok:
        raise ValueError('invalid shiprank database')


def load(path):
    """Read a versioned gzip JSON snapshot, validating its complete schema."""
    with gzip.open(path, 'rb') as f:
        blob = f.read(LIMIT+1)
    _valid(len(blob) <= LIMIT)
    version, scale, names, masks, groups = json.loads(blob)
    _valid(version == VERSION and scale == SCALE and names and groups)
    _valid(names == sorted(set(names)) and all(sc.ROUTE.fullmatch(n) for n in names))
    for mask in masks:
        _valid(mask and mask == sorted(set(mask)) and
               all(type(i) is int and 0 <= i < len(names) for i in mask))
    out, devices = {}, {}
    for tag, rows in groups:
        cc, t, fmt, policy, ep = tag
        _valid(type(cc) is int and cc >= 75 and t in (1, 4) and fmt in sc.LAYOUTS and
               policy in ('a8','a16') and ep in ('add','store','swiglu') and tuple(tag) not in out)
        bucket, seen = [], set()
        for sms, pci, repo, n, k, mask, values in rows:
            _valid(all(type(i) is int and 0 < i <= 2**24 for i in (sms, n, k)))
            _valid(all(isinstance(h, str) and len(h) == 20 and h == f'{int(h,16):020x}'
                       for h in (pci, repo)))
            _valid(devices.setdefault(pci, (cc, sms)) == (cc, sms))
            ident = (pci, repo, n, k)
            _valid(ident not in seen and type(mask) is int and 0 <= mask < len(masks))
            seen.add(ident)
            _valid(len(values) == len(masks[mask]) and min(values) == 0 and
                   all(type(v) is int and 0 <= v <= 100*SCALE for v in values))
            prices = {names[i]: v for i, v in zip(masks[mask], values)}
            key = fmt, policy, ep, n, k, t
            _valid(all(sc.eligible(key, name, cc) for name in prices))
            bucket.append(_Source(sms, pci, repo, n, k, prices))
        _valid(len({d.sms for d in bucket}) >= 2)
        out[tuple(tag)] = tuple(bucket)
    return out


def _nearest(bucket, sms, pci, repo, n, k):
    nearest = {}
    for index, d in enumerate(bucket):
        if d.sms == sms or d.pci == pci or d.repo == repo or (n,k) == (d.n,d.k):
            continue
        dist = (abs(math.log2(d.k/k)) + abs(math.log2((d.n/d.sms)/(n/sms)))
                + abs(math.log2(d.sms/sms)))
        # Bucket order preserves the original deterministic donor tie break.
        if d.sms not in nearest or (dist, index) < nearest[d.sms]:
            nearest[d.sms] = (dist, index)
    return [bucket[i] for _,i in sorted(nearest.values())[:3]]


def recommend(board, key, legal, evidence, relative, sources, repo) -> str | None:
    """Return a distinct legal route backed by all 2-3 nearest other SM classes.

    board and key come from startup projections. legal is the corresponding
    compiled shortlist. Pass the original HF repository for the queried weight.
    Missing identity, incomplete legal list or insufficient peers means abstention.
    """
    try:
        fmt, policy, ep, n, k, t = key
        cc, sms = board['cc'], board['sms']
        if not all(type(v) is int and v > 0 for v in (cc, sms, n, k, t)):
            return None
        pci, exclude = _pci(board['pci_id']), _repo(repo)
        bucket = sources.get((cc,t,fmt,policy,ep))
        names = set(legal)
        if not bucket or evidence not in names or relative not in names:
            return None
        if not all(sc.eligible(key, x, cc) for x in (evidence, relative)):
            return None
    except (ValueError, KeyError, TypeError):
        return None
    peers = _nearest(bucket, sms, pci, exclude, n, k)
    if len(peers) < 2:
        return None
    names.difference_update((evidence, relative))
    for d in peers:
        names.intersection_update(d.penalties)
    def score(name):
        return statistics.median(d.penalties[name] for d in peers), name
    return min((x for x in names if sc.eligible(key, x, cc)), key=score, default=None)
