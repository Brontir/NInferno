#!/usr/bin/env python3
"""Offline tests for collecting a paired shortlist qualification."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import measure
import prepare
import qualify


STOCK = 'rmma.m1.n1.w1x4'
PICK = 'rmma.m1.n1.w1x8'
DEVICE = 'GPU-12345678-9abc-4def-8123-456789abcdef'
ARTIFACT = 'a' * 32
BOARD = dict(cc=89, sms=60, pci_id=10114, chip='ad104')
KEY = ['q4k', 'a8', 'store', 2048, 4096, 4]
PROBLEM = 'q4k allowa8 store 2048x4096 of 2048 ggml_blocks_v1 speed'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def calibration():
    result = dict(widths=[4], board=BOARD,
                  rows=[dict(key=KEY, winner=PICK, problem=PROBLEM)])
    result['sha256'] = digest(prepare.table_bytes(result))
    return result


def item(prompt, limit=7):
    return dict(prompt=prompt, accepted=['yes'], max_tokens=limit)


def workload():
    result = dict(minimum_correct=2)
    for phase in qualify.ORDERS:
        result[phase] = [item(f'{phase} prompt {index}') for index in range(4)]
    return result


def request_record(task, fixed):
    row = dict(prompt_sha256=digest(task['prompt'].encode()), request_sha256=digest(b'request'),
               prompt_tokens=21, max_tokens=fixed or task['max_tokens'])
    if fixed:
        row['completion_tokens'] = fixed
    else:
        row['accepted_sha256'] = qualify.sha256_json(task['accepted'])
    return row


def launch(route, *, phase='decode', lanes=4, tokens=4, rows=2048, form='', table=True):
    source = form + ('.table' if table else '')
    return f'generic.q4k.a8.store.{phase}.l{lanes}{source} {route} {tokens} {rows} 4096'


def completion(*, tokens=3, answer=' yes\n', finish='stop'):
    return dict(choices=[dict(message=dict(content=answer), finish_reason=finish)],
                usage=dict(completion_tokens=tokens),
                timings=dict(cache_n=0, speculation=dict(config='plain'), predicted_n=tokens))


class InputTests(unittest.TestCase):
    def test_part_hash_is_ordered_and_requires_every_shard(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            model = root/'sample.gguf'
            model.write_bytes(b'local model')
            self.assertEqual(measure.weights(model), [model])
            self.assertEqual(measure.model_hash([model]), digest(b'local model'))
            first = root/'sample-00001-of-00002.gguf'
            second = root/'sample-00002-of-00002.gguf'
            first.write_bytes(b'first')
            with self.assertRaisesRegex(ValueError, 'missing or linked'):
                measure.weights(first)
            second.write_bytes(b'second')
            self.assertEqual(measure.weights(first), [first, second])
            self.assertEqual(measure.model_hash([first, second]),
                             digest(prepare.encode([digest(b'first'), digest(b'second')])))
            with self.assertRaisesRegex(ValueError, 'first GGUF shard'):
                measure.weights(second)
            with self.assertRaisesRegex(ValueError, 'local GGUF'):
                measure.weights(root/'absent.gguf')

    def test_linked_shard_is_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first = root/'sample-00001-of-00002.gguf'
            second = root/'sample-00002-of-00002.gguf'
            first.write_bytes(b'first')
            try:
                second.symlink_to(first)
            except OSError as exc:
                if getattr(exc, 'winerror', None) == 1314:
                    self.skipTest('Windows account lacks symlink privileges')
                raise
            with self.assertRaisesRegex(ValueError, 'missing or linked'):
                measure.weights(first)

    def test_complete_and_disjoint_tasks(self):
        data = workload()
        self.assertEqual(measure.tasks(data, 4), 2)
        self.assertEqual(measure.tasks(data, 1), 2)
        data['confirm'][0]['prompt'] = '  ' + data['screen'][0]['prompt']
        with self.assertRaisesRegex(ValueError, 'repeated prompt'):
            measure.tasks(data, 4)

    def test_invalid_budget_answers_and_phase_size(self):
        cases = [
            ('minimum', lambda d: d.update(minimum_correct=True), 'positive baseline minimum'),
            ('minimum exceeds tasks', lambda d: d.update(minimum_correct=5), 'complete groups'),
            ('short group', lambda d: d['confirm'].pop(), 'complete groups'),
            ('blank prompt', lambda d: d['screen'][0].update(prompt=' '), 'empty or repeated'),
            ('boolean budget', lambda d: d['screen'][0].update(max_tokens=True), 'answer budget'),
            ('excessive budget', lambda d: d['screen'][0].update(max_tokens=257), 'answer budget'),
            ('no answers', lambda d: d['screen'][0].update(accepted=[]), 'nonempty exact answers'),
            ('answer whitespace', lambda d: d['screen'][0].update(accepted=[' yes']),
             'nonempty exact answers'),
        ]
        for label, change, error in cases:
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, error):
                data = workload()
                change(data)
                measure.tasks(data, 4)


class RequestTests(unittest.TestCase):
    def test_request_uses_loopback_paths_and_closes_connection(self):
        connection = Mock()
        response = connection.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"ok":true}'
        with patch.object(measure.http.client, 'HTTPConnection', return_value=connection) as http:
            self.assertEqual(measure.request(1234), {'ok': True})
            self.assertEqual(measure.request(1234, b'{}'), {'ok': True})
            response.status = 503
            with self.assertRaisesRegex(ValueError, 'HTTP 503'):
                measure.request(1234)
        self.assertEqual(http.call_args_list, [
            call('127.0.0.1', 1234, timeout=2), call('127.0.0.1', 1234, timeout=300),
            call('127.0.0.1', 1234, timeout=2)])
        self.assertEqual(connection.request.call_args_list, [
            call('GET', '/v1/models'),
            call('POST', '/v1/chat/completions', b'{}', {'Content-Type': 'application/json'}),
            call('GET', '/v1/models')])
        self.assertEqual(connection.close.call_count, 3)

    def test_fixed_batch_sends_concurrent_deterministic_requests(self):
        together = threading.Barrier(4)
        sent = {}

        def request(port, body):
            self.assertEqual(port, 1234)
            payload = json.loads(body)
            prompt = payload['messages'][0]['content']
            sent[prompt] = payload
            together.wait(timeout=3)
            return completion(tokens=80, finish='length')

        items = [item(str(i)) for i in range(4)]
        # The barrier places all four starts before any stop, even on a coarse clock.
        with (patch.object(measure, 'request', side_effect=request),
              patch.object(measure, 'time', monotonic=Mock(side_effect=[3.0]*4 + [5.0]*4)),
              ThreadPoolExecutor(4) as pool):
            elapsed, results = measure.batch(pool, (1234, 'lab-model'), items, 80)
        self.assertEqual(elapsed, 2.0)
        self.assertEqual([r['task'] for r in results], [digest(i['prompt'].encode()) for i in items])
        self.assertEqual([r['tokens'] for r in results], [80]*4)
        for i in items:
            self.assertEqual(sent[i['prompt']], dict(
                model='lab-model', messages=[dict(role='user', content=i['prompt'])],
                temperature=0, seed=391, chat_template_kwargs=dict(enable_thinking=False),
                max_tokens=80, ignore_eos=True))
        for result, i in zip(results, items, strict=True):
            payload = dict(sent[i['prompt']])
            del payload['model']
            self.assertEqual(result['workload']['request_sha256'], digest(prepare.encode(payload)))
            self.assertEqual(result['workload']['completion_tokens'], 80)

    def test_natural_answers_require_exact_text_and_stop(self):
        responses = [completion(), completion(answer='Yes'), completion(finish='length'),
                     completion(answer=None)]
        for response, expected in zip(responses, [True, False, False, False], strict=True):
            with self.subTest(response=response), ThreadPoolExecutor(1) as pool:
                with patch.object(measure, 'request', return_value=response) as http:
                    _, (result,) = measure.batch(pool, (1234, 'lab'), [item('question', 11)], None)
                body = json.loads(http.call_args.args[1])
                self.assertEqual(body['max_tokens'], 11)
                self.assertNotIn('ignore_eos', body)
                self.assertIs(result['ok'], expected)
                answer = (response['choices'][0]['message']['content'] or '').strip()
                self.assertEqual(result['answer'], digest(answer.encode()))
                self.assertEqual(result['workload']['accepted_sha256'], digest(prepare.encode(['yes'])))
                self.assertNotIn('completion_tokens', result['workload'])

    def test_unexpected_request_execution_fails(self):
        cases = [dict(cache_n=1), dict(speculation=dict(config='mtp')), dict(predicted_n=2)]
        for timings in cases:
            with self.subTest(timings=timings), ThreadPoolExecutor(1) as pool:
                response = completion()
                response['timings'].update(timings)
                with patch.object(measure, 'request', return_value=response):
                    with self.assertRaisesRegex(ValueError, 'unexpected request execution'):
                        measure.batch(pool, (1234, 'lab'), [item('one')], None)
        with ThreadPoolExecutor(1) as pool, patch.object(measure, 'request', return_value=completion()):
            with self.assertRaisesRegex(ValueError, 'short fixed-budget response'):
                measure.batch(pool, (1234, 'lab'), [item('one')], 80)


class TraceTests(unittest.TestCase):
    def test_same_name_fallback_vetoes_another_confirmed_change(self):
        cal = calibration()
        other = ['q4k', 'a8', 'store', 4096, 4096, 4]
        cal['rows'].append(dict(key=other, winner='r8.w4r1'))
        lines = [launch(PICK), launch('r8.w4r1', rows=4096)]
        self.assertEqual(len(measure.routes_seen(lines, cal, expect_table=True)), 2)
        lines.append(launch('r8.w4r1', rows=4096, table=False))
        with self.assertRaisesRegex(measure.UnverifiedRoutes, 'shortlist authority'):
            measure.routes_seen(lines, cal, expect_table=True)
        # A trace from the same graph outside the calibrated width does not count.
        lines[-1] = launch('r8.w4r1', rows=4096, lanes=1, table=False)
        self.assertEqual(len(measure.routes_seen(lines, cal, expect_table=True)), 2)

    def test_resolved_routes_require_matching_decode_width_and_lanes(self):
        cal = calibration()
        key = digest(prepare.encode(KEY))
        ignored = [launch(STOCK, phase='prefill'), launch(STOCK, lanes=1),
                   launch(STOCK, tokens=1), launch(STOCK, rows=4096),
                   'attn_nvfp4_input a16 4 2048 4096']
        self.assertEqual(measure.routes_seen(ignored, cal), {})
        self.assertEqual(measure.routes_seen(ignored+[launch(PICK), launch(PICK)], cal), {key: PICK})
        # A gated pair's launch stands for either half's call.
        self.assertEqual(measure.routes_seen([launch(PICK, form='.pair')], cal), {key: PICK})
        with self.assertRaises(ValueError):
            measure.routes_seen([launch(PICK), launch(STOCK)], cal)

    def test_graph_replays_use_timed_windows_and_deduplicate_launches(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/'launches.txt').write_text('\n'.join([
                'capture.1.'+launch(PICK), 'capture.2.'+launch(STOCK),
                'capture.3.'+launch(STOCK), 'capture.4.'+launch(PICK, rows=4096),
                'capture.5.'+launch(PICK),
                launch(STOCK, rows=8192)]))
            self.assertEqual(list(measure.replayed_lines(folder, [(1., 2.)])), [])
            (folder/'replays.txt').write_text(
                '500000000 2\n1250000000 1\n1500000000 1\n'
                '3000000000 3\n4250000000 4\n4500000000 5\n')
            actual = measure.replayed_lines(folder, [(1., 2.), (4., 5.)])
            self.assertCountEqual(actual, [launch(PICK), launch(PICK, rows=4096)])
            for invalid in ['not-a-timestamp 1', '1234567890 0', '-1 1']:
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    (folder/'replays.txt').write_text(invalid)
                    measure.replayed_lines(folder, [(1., 2.)])

    def test_start_record_requires_one_start_and_reads_native_artifact_and_gpu(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            log = folder/'requests.jsonl'
            observed = f'observed.artifact_id\t{ARTIFACT}\n'
            start = dict(event='server_start', environment=dict(gpu_uuid=DEVICE),
                         decision=dict(observed=observed))
            request = dict(event='request')
            log.write_bytes(prepare.encode(request)+prepare.encode(start)+prepare.encode(request))
            with patch.object(measure.manifest, 'compact', return_value={'status': 'ok'}) as compact:
                self.assertEqual(measure.start_record(folder),
                                 ({'status': 'ok', 'artifact_id': ARTIFACT}, DEVICE))
                compact.assert_called_once_with(start)
                for events in [[], [start, start]]:
                    log.write_bytes(b''.join(map(prepare.encode, events)))
                    with self.assertRaises(ValueError):
                        measure.start_record(folder)
                for bad in (None, '', 'observed.artifact_id\tunreadable\n', observed * 2):
                    with self.subTest(observed=bad), self.assertRaises(ValueError):
                        log.write_bytes(prepare.encode(dict(start, decision=dict(observed=bad))))
                        measure.start_record(folder)


class CollectionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = SimpleNamespace(out=root/'report', routes=root/'routes', model=root/'model.gguf',
                                    server=root/'ninferno-serve', strategy='race', width=4)
        tuner = self.args.routes/'tuner'
        tuner.mkdir(parents=True)
        (tuner/'dense_tune.json').write_bytes(b'{}')
        self.args.model.write_bytes(b'model')
        self.args.server.write_bytes(b'server')
        self.cal = calibration()
        self.stock = dict(board=BOARD, inputs_sha256=digest(b'inputs'), routes={PROBLEM: STOCK},
                          policy='evidence', artifact_id=ARTIFACT)
        self.identity = dict(model_sha256=digest(b'model'), server_sha256=digest(b'server'),
                             device=DEVICE, width=4)

    @contextmanager
    def server(self, args, folder, policy):
        folder.mkdir()
        trace = launch(STOCK, table=False) if policy == 'evidence' else launch(PICK)
        (folder/'launches.txt').write_text('capture.1.'+trace+'\n'+'capture.2.'+launch(STOCK)+'\n')
        (folder/'replays.txt').write_text('750000000 2\n1250000000 1\n5250000000 2\n')
        yield 1234, 'lab'

    def test_arm_counts_only_timed_tokens_and_records_natural_task_hashes(self):
        self.args.out.mkdir()
        items = workload()['confirm']+[item(f'extra {i}') for i in range(4)]
        inv = dict(self.stock, policy='shortlist')

        def batch(_pool, endpoint, group, fixed):
            self.assertEqual(endpoint, (1234, 'lab'))
            elapsed = {24: 100, 80: 2, None: 15}[fixed]
            start = {24: 0.5, 80: 1.0 if group == items[:4] else 3.0, None: 5.0}[fixed]
            rows = [dict(start=start, stop=start+1.0, tokens=fixed or 3,
                         task=digest(i['prompt'].encode()), ok=True, answer=digest(b'yes'),
                         workload=request_record(i, fixed)) for i in group]
            return elapsed, rows

        with (patch.object(measure, 'server', self.server),
              patch.object(measure, 'batch', side_effect=batch) as batches,
              patch.object(measure, 'start_record', return_value=(inv, DEVICE)),
              patch.object(measure.prepare, 'verify_loaded') as verify):
            result = measure.arm(self.args, 'confirm-0-shortlist', 'shortlist', items,
                                 self.cal, self.stock, self.identity)
        self.assertEqual([c.args[3] for c in batches.call_args_list], [24, 80, 80, None, None])
        self.assertEqual([c.args[2] for c in batches.call_args_list],
                         [items[:4], items[:4], items[4:], items[:4], items[4:]])
        self.assertEqual(result['seconds'], 4)
        self.assertEqual(result['tokens'], 640)
        self.assertEqual(result['routes'], {digest(prepare.encode(KEY)): PICK})
        self.assertEqual(result['answers'], {digest(i['prompt'].encode()): True for i in items})
        self.assertEqual(result['workload'], dict(timed=[request_record(i, 80) for i in items],
                                                  qa=[request_record(i, None) for i in items]))
        self.assertEqual(result['table_sha256'], self.cal['sha256'])
        folder = self.args.out/'confirm-0-shortlist'
        self.assertEqual(json.loads((folder/'windows.json').read_bytes()), [[1., 2.], [3., 4.]])
        scores = json.loads((folder/'answers.json').read_bytes())
        self.assertEqual(scores, dict.fromkeys(result['answers'], digest(b'yes')))
        verify.assert_called_once_with(inv, self.cal)

    def test_arm_declines_an_unverified_launch_without_losing_observations(self):
        self.args.out.mkdir()
        items = workload()['screen']
        inv = dict(self.stock, policy='shortlist')

        def batch(_pool, endpoint, group, fixed):
            rows = [dict(start=1.0, stop=2.0, tokens=fixed or 3, task=digest(i['prompt'].encode()),
                         ok=True, answer=digest(b'yes'), workload=request_record(i, fixed))
                    for i in group]
            return 1, rows

        for name, calls, why in [('unpriced', [launch(PICK, table=False)],
                                  'missing launch-checked shortlist authority'),
                                 ('fallback', [launch(STOCK)], 'resolved route mismatch'),
                                 ('mixed', [launch(PICK), launch(STOCK)], 'ambiguous timed decode route')]:
            with (self.subTest(name=name), patch.object(measure, 'server', self.server),
                  patch.object(measure, 'batch', side_effect=batch),
                  patch.object(measure, 'start_record', return_value=(inv, DEVICE)),
                  patch.object(measure, 'replayed_lines', return_value=calls),
                  patch.object(measure.prepare, 'verify_loaded')):
                arm = measure.arm(self.args, name, 'shortlist', items, self.cal,
                                  self.stock, self.identity)
                self.assertEqual(arm['routes'], {})
                self.assertEqual(len(arm['answers']), len(items))
                note = json.loads((self.args.out/name/'unverified_routes.json').read_bytes())
                self.assertEqual(note, {'reason': why})

    def test_arm_rejects_identity_drift(self):
        self.args.out.mkdir()
        items = workload()['screen']
        inv = dict(self.stock, policy='shortlist')
        cases = [('device', inv, 'other-device', self.cal, 'device, decision inputs or policy'),
                 ('inputs', dict(inv, inputs_sha256=digest(b'other')), DEVICE, self.cal,
                  'device, decision inputs or policy'),
                 ('artifact', dict(inv, artifact_id='b' * 32), DEVICE, self.cal,
                  'loaded native artifact changed')]
        for name, inventory, device, table, error in cases:
            with (self.subTest(name=name), patch.object(measure, 'server', self.server),
                  patch.object(measure, 'batch', return_value=(1, [dict(
                      start=1.0, stop=2.0, tokens=80, task=digest(b'task'), ok=True,
                      answer=digest(b'yes'), workload=request_record(items[0], 80))])),
                  patch.object(measure, 'start_record', return_value=(inventory, device)),
                  patch.object(measure.prepare, 'verify_loaded')):
                with self.assertRaisesRegex(ValueError, error):
                    measure.arm(self.args, name, 'shortlist', items, table, self.stock, self.identity)

    def test_measure_pairs_disjoint_phase_tasks_and_produces_auditable_files(self):
        data = workload()
        key = digest(prepare.encode(KEY))

        def arm(args, name, policy, items, cal, stock, identity):
            self.assertEqual(cal, self.cal)
            self.assertEqual(stock, self.stock)
            self.assertEqual(identity, self.identity)
            return dict(policy=policy, identity=identity, tokens=80*len(items),
                        seconds=10 if policy == 'evidence' else 9.9,
                        answers={digest(i['prompt'].encode()): True for i in items},
                        workload=dict(timed=[request_record(i, 80) for i in items],
                                      qa=[request_record(i, None) for i in items]),
                        routes={key: STOCK if policy == 'evidence' else PICK},
                        table_sha256=cal['sha256'] if policy == 'shortlist' else None)

        with (patch.object(measure, 'server', self.server),
              patch.object(measure, 'start_record', return_value=(self.stock, DEVICE)),
              patch.object(measure.prepare, 'fit', return_value=self.cal) as fit,
              patch.object(measure, 'arm', side_effect=arm) as arms, redirect_stdout(io.StringIO())):
            result = measure.measure(self.args, data)

        fit.assert_called_once_with(self.args.server, self.stock, [4], None, race=True)
        expected = [(f'{phase}-{i}-{policy}', policy, data[phase])
                    for phase, orders in qualify.ORDERS.items()
                    for i, order in enumerate(orders) for policy in order]
        self.assertEqual([c.args[1:4] for c in arms.call_args_list], expected)
        self.assertEqual(result['policy'], 'shortlist')
        self.assertEqual(result['identity'], self.identity)
        self.assertEqual(result['reasons'], [])
        self.assertEqual(json.loads((self.args.out/'decision.json').read_bytes()), result)
        self.assertEqual(json.loads((self.args.out/'audit.json').read_bytes()), self.cal)
        table = self.args.out/'selected'/'tuner'/'shortlist.json'
        self.assertEqual(measure.file_hash(table), self.cal['sha256'])
        observations = json.loads((self.args.out/'observations.json').read_bytes())
        self.assertEqual(qualify.qualify(observations, minimum_correct=2), result)
        self.assertEqual(result['phases']['screen']['workload_sha256'],
                         qualify.sha256_json(observations['screen'][0][0]['workload']))

        no_match = deepcopy(observations)
        no_match['confirm'][0][0]['routes'].clear()
        rejected = qualify.qualify(no_match, minimum_correct=2)
        self.assertEqual(rejected['policy'], 'evidence')
        self.assertIn('confirm pair 1 had no matched decode route change', rejected['reasons'])

    def test_changed_model_discards_the_qualification(self):
        def arm(*_args):
            self.args.model.write_bytes(b'changed')
            return {}

        with (patch.object(measure, 'server', self.server),
              patch.object(measure, 'start_record', return_value=(self.stock, DEVICE)),
              patch.object(measure.prepare, 'fit', return_value=self.cal),
              patch.object(measure, 'arm', side_effect=arm), redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(ValueError, 'weights or binary changed'):
                measure.measure(self.args, workload())
        self.assertFalse((self.args.out/'decision.json').exists())

    def test_refuses_output_inside_stock_before_starting_any_server(self):
        self.args.out = self.args.routes/'report'
        with patch.object(measure, 'server') as server:
            with self.assertRaisesRegex(ValueError, 'outside the stock route tree'):
                measure.measure(self.args, workload())
        server.assert_not_called()
        self.assertFalse(self.args.out.exists())


if __name__ == '__main__':
    unittest.main()
