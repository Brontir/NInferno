#!/usr/bin/env python3
"""Compare a prepared lab table with Evidence on a local GGUF. No permanent server."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import NamedTuple

import manifest
import prepare
import qualify
from qualify import require


class UnverifiedRoutes(ValueError):
    """The timed arm cannot establish that the isolated picks ran."""


class Endpoint(NamedTuple):
    port: int
    model_id: str
    api_key: str


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def weights(model):
    """The first shard identifies a set. Hash every part, including a Qwen4 engram."""
    require(model.suffix.lower() == '.gguf' and model.is_file(), 'expected a local GGUF')
    match = re.fullmatch(r'(.*)-([0-9]{5})-of-([0-9]{5})\.gguf', model.name,
                         flags=re.IGNORECASE | re.ASCII)
    if not match:
        return [model]
    stem, index, total = match.groups()
    require(index == '00001' and 1 <= int(total) <= 1024, 'expected the first GGUF shard')
    shards = [model.with_name(f'{stem}-{i:05d}-of-{total}.gguf') for i in range(1, int(total)+1)]
    require(all(p.is_file() and not p.is_symlink() for p in shards), 'missing or linked GGUF shard')
    return shards


def model_hash(shards):
    hashes = [file_hash(p) for p in shards]
    return hashes[0] if len(hashes) == 1 else hashlib.sha256(prepare.encode(hashes)).hexdigest()


def tasks(workload, width):
    minimum = workload['minimum_correct']
    require(type(minimum) is int and minimum > 0, 'expected a positive baseline minimum')
    seen = set()
    for phase in qualify.ORDERS:
        items = workload[phase]
        require(isinstance(items, list) and len(items) >= max(minimum, width)
                and len(items) % width == 0, 'need complete groups in each phase')
        for item in items:
            text, accepted, limit = item['prompt'], item['accepted'], item['max_tokens']
            require(isinstance(text, str) and text.strip() and text.strip() not in seen,
                    'empty or repeated prompt')
            seen.add(text.strip())
            require(type(limit) is int and 1 <= limit <= 256, 'invalid answer budget')
            require(isinstance(accepted, list) and accepted and
                    all(isinstance(s, str) and s.strip() == s and s for s in accepted),
                    'expected nonempty exact answers')
    return minimum


def request(port, body=None, api_key=None):
    con = http.client.HTTPConnection('127.0.0.1', port, timeout=300 if body else 2)
    headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    try:
        if body:
            headers['Content-Type'] = 'application/json'
            con.request('POST', '/v1/chat/completions', body, headers)
        elif headers:
            con.request('GET', '/v1/models', headers=headers)
        else:
            con.request('GET', '/v1/models')
        response = con.getresponse()
        require(response.status == 200, f'server returned HTTP {response.status}')
        return json.loads(response.read(4_000_000))
    finally:
        con.close()


@contextmanager
def server(args, folder, policy):
    folder.mkdir()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    home = args.out/'home'
    home.mkdir(exist_ok=True)
    env = {k: os.environ[k] for k in ('PATH', 'LANG', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES')
           if k in os.environ}
    api_key = os.urandom(32).hex()
    env.update(HOME=str(home), XDG_CACHE_HOME=str(home/'cache'), HF_HOME=str(home/'hf'),
               HF_HUB_OFFLINE='1', NINFERNO_UPDATE_CHECK='0', NINFERNO_HUB_REVISION_TTL='0',
               NINFERNO_API_KEY=api_key)
    if getattr(args, 'trace', True):
        env.update(NINFERNO_PROJECTION_RECORD=str(folder/'launches.txt'),
                   NINFERNO_GRAPH_RECORD=str(folder/'replays.txt'))
    routes = args.routes if policy == 'evidence' else args.out/'selected'
    # A per-run identifier prevents accidentally accepting another listener on the port.
    model_id = 'lab-' + os.urandom(8).hex()
    cmd = [args.server, args.model, '--route-policy', policy, '--route-dir', routes,
           '--host', '127.0.0.1', '--port', str(port), '--model-id', model_id,
           '--request-log-jsonl', folder/'requests.jsonl', '--max-context', '4096',
           '--max-concurrency', str(args.width), '--no-prefix-reuse', '--spec', 'none',
           '--drafter-download', 'off', '--greedy']
    with (folder/'server.log').open('wb') as log:
        proc = subprocess.Popen(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            until = time.monotonic() + 900
            while time.monotonic() < until:
                require(proc.poll() is None, f'server startup failed in {folder.name}')
                try:
                    models = request(port, api_key=api_key)['data']
                    require(any(m['id'] == model_id for m in models), 'unexpected local server')
                    break
                except (OSError, http.client.HTTPException):
                    time.sleep(.25)
            else:
                raise TimeoutError('server did not start')
            yield Endpoint(port, model_id, api_key)
        finally:
            for sig, timeout in ((signal.SIGINT, 90), (signal.SIGTERM, 8), (signal.SIGKILL, 8)):
                if proc.poll() is not None:
                    break
                try:
                    os.killpg(proc.pid, sig)
                    proc.wait(timeout)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    continue
            require(proc.poll() in (0, -signal.SIGINT, 130), 'server exited abnormally')


def batch(pool, endpoint, items, fixed):
    port, model_id, *credentials = endpoint
    ready = threading.Barrier(len(items))

    def submit(item):
        body = dict(messages=[dict(role='user', content=item['prompt'])],
                    temperature=0, seed=391, chat_template_kwargs=dict(enable_thinking=False),
                    max_tokens=fixed or item['max_tokens'])
        if fixed:
            body['ignore_eos'] = True
        payload = prepare.encode(dict(body, model=model_id))
        task = hashlib.sha256(item['prompt'].encode()).hexdigest()
        workload = dict(prompt_sha256=task, request_sha256=qualify.sha256_json(body),
                        max_tokens=body['max_tokens'])
        if not fixed:
            workload['accepted_sha256'] = qualify.sha256_json(sorted(set(item['accepted'])))
        ready.wait(timeout=20)
        start = time.monotonic()
        response = request(port, payload, *credentials)
        stop = time.monotonic()
        choice = response['choices'][0]
        usage = response['usage']
        tokens = usage['completion_tokens']
        prompt_tokens = usage.get('prompt_tokens')
        timings = response['timings']
        require(timings['cache_n'] == 0 and timings['speculation']['config'] == 'plain'
                and timings['predicted_n'] + timings.get('injected_n', 0) == tokens, 'unexpected request execution')
        if credentials:
            require(type(prompt_tokens) is int and prompt_tokens > 0
                    and type(tokens) is int and tokens >= 0
                    and timings['prompt_n'] == prompt_tokens, 'invalid response token usage')
        require(not fixed or tokens == fixed, 'short fixed-budget response')
        answer = (choice['message'].get('content') or '').strip()
        ok = choice['finish_reason'] == 'stop' and answer in item['accepted']
        workload['prompt_tokens'] = prompt_tokens
        if fixed:
            workload['completion_tokens'] = tokens
        return dict(start=start, stop=stop, tokens=tokens, prompt_tokens=prompt_tokens, ok=ok,
                     task=task, answer=hashlib.sha256(answer.encode()).hexdigest(),
                     workload=workload)

    results = list(pool.map(submit, items))
    return max(r['stop'] for r in results) - min(r['start'] for r in results), results


def replayed_lines(folder, windows):
    """Match captured projections to graph launches inside the fixed-length batches.

    On Linux the server's steady clock and Python's monotonic clock both use
    CLOCK_MONOTONIC. No record from startup, warm-up or QA is a timed observation.
    """
    captures = folder/'launches.txt'
    replays = folder/'replays.txt'
    if not captures.is_file() or not replays.is_file():
        return []
    used = set()
    for line in replays.read_text().splitlines():
        stamp, graph = map(int, line.split())
        require(stamp > 0 and graph > 0, 'invalid replay')
        if any(start <= stamp / 1e9 <= stop for start, stop in windows):
            used.add(graph)
    lines = set()
    for line in captures.read_text().splitlines():
        if line.startswith('capture.'):
            _, graph, call = line.split('.', 2)
            if int(graph) in used and call.startswith('generic.'):
                lines.add(call)
    return sorted(lines)


def routes_seen(lines, cal, inventory=None, *, expect_table=False):
    """Only unambiguous resolved calls for the requested decode width and lanes."""
    width, = cal['widths']
    covered = {tuple(row['key']) for row in cal['rows']}
    expected = covered
    if inventory is not None:
        # A trace loses the parent, layout, plane offsets and mode from the startup key.
        # Count all startup aliases, including projections ineligible for calibration.
        policies = {'a16only': 'a16', 'allowa8': 'a8', 'allowa4': 'a4'}
        counts = Counter()
        for problem in inventory:
            fmt, policy, ep, dimensions, _ = problem.removeprefix('routes.').split(maxsplit=4)
            n, k = map(int, dimensions.split('x'))
            counts[fmt, policies[policy], ep, n, k, width] += 1
        expected = {key for key in expected if counts[key] == 1}
    seen = defaultdict(set)
    for line in lines:
        if not line.startswith('generic.'):
            continue
        op, route, t, n, k = line.split()
        # A gated pair's one launch stands for its halves' calls ('.pair').
        call = op.removesuffix('.table').removesuffix('.pair')
        _, fmt, act, ep, phase, lanes = call.split('.')
        if phase != 'decode' or int(t) != width or lanes != f'l{width}':
            continue
        key = fmt, act, ep, int(n), int(k), width
        # A fallback can have the same schedule name with different activation preparation.
        # An aliased trace cannot prove which call fell back, so decline the entire arm.
        if expect_table and key in covered and not op.endswith('.table'):
            raise UnverifiedRoutes('missing launch-checked shortlist authority')
        if key in expected:
            seen[key].add(route)
    if any(len(routes) != 1 for routes in seen.values()):
        raise UnverifiedRoutes('ambiguous timed decode route')
    return {hashlib.sha256(prepare.encode(key)).hexdigest(): next(iter(routes))
            for key, routes in seen.items()}


def start_record(folder):
    with (folder/'requests.jsonl').open() as stream:
        event, = (e for e in map(json.loads, stream) if e['event'] == 'server_start')
    inventory = manifest.compact(event)
    observed = event['decision'].get('observed')
    require(isinstance(observed, str), 'missing observed native artifact identity')
    artifact_id = manifest._lines(observed).get('observed.artifact_id', '')
    require(re.fullmatch(r'[0-9a-f]{32}', artifact_id) is not None,
            'invalid observed native artifact identity')
    inventory['artifact_id'] = artifact_id
    return inventory, event['environment']['gpu_uuid']


def verify_request_usage(folder, rows):
    """Match every finished generation, including warm-up and QA, to the client."""
    expected = Counter((row['prompt_tokens'], row['tokens'], 0) for row in rows)
    observed = Counter()
    with (folder/'requests.jsonl').open() as stream:
        for event in map(json.loads, stream):
            if event['event'] == 'request_done':
                usage = event['result']
                observed[usage['prompt_tokens'], usage['completion_tokens'],
                         usage['prefix_cache_hit_tokens']] += 1
    require(observed == expected, 'server request count or token usage does not match the client')


def arm(args, name, policy, items, cal, stock, identity):
    folder = args.out/name
    width = args.width
    batches = [items[i:i+width] for i in range(0, len(items), width)]
    seconds = 0.0
    tokens = 0
    answers = {}
    actual = {}
    windows = []
    workload = dict(timed=[], qa=[])
    with server(args, folder, policy) as endpoint, ThreadPoolExecutor(width) as pool:
        _, warm = batch(pool, endpoint, batches[0], 24)
        requests = list(warm)
        for group in batches:
            elapsed, results = batch(pool, endpoint, group, 80)
            requests.extend(results)
            windows.append((min(r['start'] for r in results), max(r['stop'] for r in results)))
            workload['timed'].extend(r['workload'] for r in results)
            seconds += elapsed
            tokens += sum(r['tokens'] for r in results)
        for group in batches:
            _, results = batch(pool, endpoint, group, None)
            requests.extend(results)
            for row in results:
                workload['qa'].append(row['workload'])
                answers[row['task']] = row['ok']
                actual[row['task']] = row['answer']
    if isinstance(endpoint, Endpoint):
        verify_request_usage(folder, requests)
    inv, device = start_record(folder)
    require(inv['board'] == stock['board'] and inv['inputs_sha256'] == stock['inputs_sha256']
            and device == identity['device'] and inv['policy'] == policy,
            'device, decision inputs or policy changed')
    require(inv['artifact_id'] == stock['artifact_id'], 'loaded native artifact changed')
    if policy == 'shortlist':
        prepare.verify_loaded(inv, cal)
    else:
        require(inv['routes'] == stock['routes'], 'Evidence changed across arms')
    (folder/'windows.json').write_bytes(prepare.encode(windows))
    try:
        observed = routes_seen(replayed_lines(folder, windows), cal, inv['routes'],
                               expect_table=policy == 'shortlist')
        if policy == 'shortlist':
            for row in cal['rows']:
                key = hashlib.sha256(prepare.encode(row['key'])).hexdigest()
                if key in observed and observed[key] != row['winner']:
                    raise UnverifiedRoutes('resolved route mismatch')
    except UnverifiedRoutes as error:
        # A legal fallback can occur after startup, e.g. with a smaller arena during
        # capture. Disqualify the whole arm even if another key still shows a win.
        observed = {}
        (folder/'unverified_routes.json').write_bytes(prepare.encode({'reason': str(error)}))
    (folder/'answers.json').write_bytes(prepare.encode(actual))
    return dict(policy=policy, identity=identity, tokens=tokens, seconds=seconds, answers=answers,
                 routes=observed, workload=workload,
                 table_sha256=cal['sha256'] if policy == 'shortlist' else None)


def measure(args, workload):
    minimum = tasks(workload, args.width)
    require(not args.out.is_relative_to(args.routes) and (args.routes/'tuner/dense_tune.json').is_file(),
            'need a fresh directory outside the stock route tree')
    shards = weights(args.model)
    args.out.mkdir(parents=True, exist_ok=False)
    initial = args.out/'startup'
    executable = file_hash(args.server)
    model = model_hash(shards)
    with server(args, initial, 'evidence'):
        pass
    stock, device = start_record(initial)
    stock['gpu_uuid'] = device
    identity = dict(model_sha256=model, server_sha256=executable, device=device, width=args.width)
    cal = prepare.fit(args.server, stock, [args.width], None, **{args.strategy: True})
    (args.out/'audit.json').write_text(json.dumps(cal, allow_nan=False) + '\n', encoding='utf-8')
    require(cal['rows'], 'no supported projections')
    prepare.install(args.routes, args.out/'selected', cal)
    data = dict(schema=qualify.SCHEMA, table_sha256=cal['sha256'])
    for phase, orders in qualify.ORDERS.items():
        data[phase] = []
        for i, order in enumerate(orders):
            pair = []
            for policy in order:
                name = f'{phase}-{i}-{policy}'
                print(name, flush=True)
                pair.append(arm(args, name, policy, workload[phase], cal, stock, identity))
            data[phase].append(pair)
    require(file_hash(args.server) == executable and model_hash(shards) == model,
            'weights or binary changed during measurement')
    result = qualify.qualify(data, minimum_correct=minimum)
    (args.out/'observations.json').write_bytes(prepare.encode(data))
    (args.out/'decision.json').write_bytes(prepare.encode(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('server', 'model', 'routes', 'out', 'workload'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--width', type=int, required=True, choices=(1, 4))
    parser.add_argument('--strategy', choices=('adaptive', 'race', 'exhaustive'), default='adaptive')
    args = parser.parse_args()
    require(sys.platform.startswith('linux'), 'requires Linux monotonic timestamps and process groups')
    args.server, args.model, args.routes = (p.resolve(strict=True) for p in
                                            (args.server, args.model, args.routes))
    args.out = args.out.resolve()
    workload = json.loads(args.workload.read_text(encoding='utf-8'), object_pairs_hook=qualify.unique_fields)
    result = measure(args, workload)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
