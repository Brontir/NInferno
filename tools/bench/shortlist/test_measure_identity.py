"""Offline regressions for service measurement identity and isolation."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch

import measure
import prepare


class MeasurementIdentity(unittest.TestCase):
    def test_mixed_case_split_hashes_only_the_same_canonical_parts_as_the_converter(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            alias = root/'model-00001-OF-00002.GGUF'
            first = root/'model-00001-of-00002.gguf'
            second = root/'model-00002-of-00002.gguf'
            alias.write_bytes(b'alias')
            first.write_bytes(b'first')
            with self.assertRaisesRegex(ValueError, 'missing or linked'):
                measure.weights(alias)
            second.write_bytes(b'second')
            self.assertEqual(measure.weights(alias), [first, second])
            self.assertEqual(measure.model_hash(measure.weights(alias)),
                             measure.model_hash([first, second]))
            wrong_index = root/'model-00002-OF-00002.GGUF'
            wrong_index.write_bytes(b'not the first part')
            with self.assertRaisesRegex(ValueError, 'first GGUF shard'):
                measure.weights(wrong_index)

    def test_excluded_startup_alias_cannot_confirm_a_route(self):
        key = ('q4k', 'a8', 'store', 2048, 4096, 4)
        distinct = ('q4k', 'a8', 'store', 4096, 4096, 4)
        winner = 'ggml_vec'
        cal = dict(widths=[4], rows=[dict(key=key, winner=winner), dict(key=distinct, winner=winner)])
        expected = 'routes.q4k allowa8 store 2048x4096 of 2048 ggml_blocks_v1 speed'
        other = 'routes.q4k allowa8 store 4096x4096 of 4096 ggml_blocks_v1 speed'
        lines = ['generic.q4k.a8.store.decode.l4 ggml_vec 4 2048 4096',
                 'generic.q4k.a8.store.decode.l4 ggml_vec 4 4096 4096']

        def digest(shape):
            return hashlib.sha256(prepare.encode(shape)).hexdigest()

        self.assertEqual(measure.routes_seen(lines, cal, [expected, other]),
                         {digest(key): winner, digest(distinct): winner})
        for alias in (expected.replace(' speed', ' invariant'),
                      expected.replace('of 2048', 'of 8192'),
                      expected + ' planes+0,1,2'):
            with self.subTest(alias=alias):
                self.assertEqual(measure.routes_seen(lines, cal, [expected, other, alias]),
                                 {digest(distinct): winner})

    def test_request_usage_ignores_startup_and_checks_all_completed_generations(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            log = folder/'requests.jsonl'
            start = dict(event='server_start')
            ready = dict(event='metrics', kind='readiness')
            result = dict(prompt_tokens=21, completion_tokens=80, prefix_cache_hit_tokens=0)
            done = dict(event='request_done', result=result)
            qa = dict(event='request_done', result=dict(result, completion_tokens=3))
            rows = [dict(prompt_tokens=21, tokens=3), dict(prompt_tokens=21, tokens=80)]

            def write(events):
                log.write_bytes(b''.join(map(prepare.encode, events)))

            write([start, ready, ready, done, qa])
            measure.verify_request_usage(folder, rows)
            cached = dict(qa, result=dict(qa['result'], prefix_cache_hit_tokens=1))
            for wrong in ([done], [done, qa, qa], [done, cached]):
                with self.subTest(wrong=wrong):
                    write([start, ready, *wrong])
                    with self.assertRaisesRegex(ValueError, 'request count or token usage'):
                        measure.verify_request_usage(folder, rows)

    def test_arm_rejects_an_extra_completed_generation(self):
        with TemporaryDirectory() as temp:
            args = SimpleNamespace(out=Path(temp), width=1)
            endpoint = measure.Endpoint(1234, 'model', 'key')
            events = []
            stock = dict(board={}, inputs_sha256='inputs', routes={}, policy='evidence',
                         artifact_id='a' * 32)
            identity = dict(device='device')
            cal = dict(widths=[1], rows=[])
            items = [dict(prompt='question', accepted=['yes'], max_tokens=8)]

            @contextmanager
            def server(_args, folder, _policy):
                folder.mkdir()
                yield endpoint
                (folder/'requests.jsonl').write_bytes(b''.join(map(prepare.encode, events)))

            def request(_port, body, _key):
                request = json.loads(body)
                tokens = request['max_tokens'] if request.get('ignore_eos') else 3
                usage = dict(prompt_tokens=21, completion_tokens=tokens)
                events.append(dict(event='request_done', result=dict(usage, prefix_cache_hit_tokens=0)))
                return dict(choices=[dict(message=dict(content='yes'), finish_reason='stop')],
                            usage=usage, timings=dict(cache_n=0, prompt_n=21, predicted_n=tokens,
                                                      speculation=dict(config='plain')))

            with (patch.object(measure, 'server', side_effect=server),
                  patch.object(measure, 'request', side_effect=request),
                  patch.object(measure, 'start_record', return_value=(stock, 'device'))):
                arm = measure.arm(args, 'valid', 'evidence', items, cal, stock, identity)
                self.assertEqual(arm['tokens'], 80)
                self.assertEqual(len(events), 3)
                events[:] = events[:1]
                with self.assertRaisesRegex(ValueError, 'request count or token usage'):
                    measure.arm(args, 'extra', 'evidence', items, cal, stock, identity)

    def test_service_uses_private_credentials_for_readiness_and_requests(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(out=root, server=root/'serve', model=root/'model.gguf',
                                   routes=root/'routes', width=1, trace=False)
            process = Mock()
            process.poll.side_effect = [None, None, None, 0, 0]
            sock = MagicMock()
            sock.__enter__.return_value.getsockname.return_value = ('127.0.0.1', 1234)

            def response(port, body=None, api_key=None):
                self.assertEqual(port, 1234)
                self.assertEqual(api_key, spawn.call_args.kwargs['env']['NINFERNO_API_KEY'])
                if body is None and http.call_count == 1:
                    raise OSError('starting')
                if body is None:
                    argv = spawn.call_args.args[0]
                    return dict(data=[dict(id=argv[argv.index('--model-id') + 1])])
                self.assertEqual(json.loads(body)['model'], endpoint.model_id)
                return dict(choices=[dict(message=dict(content='yes'), finish_reason='stop')],
                            usage=dict(prompt_tokens=21, completion_tokens=3),
                            timings=dict(cache_n=0, prompt_n=21, predicted_n=3,
                                         speculation=dict(config='plain')))

            with (patch.object(measure.socket, 'socket', return_value=sock),
                  patch.object(measure.subprocess, 'Popen', return_value=process) as spawn,
                  patch.object(measure.os, 'killpg', create=True),
                  patch.object(measure.signal, 'SIGKILL', 9, create=True),
                  patch.object(measure.time, 'sleep'),
                  patch.object(measure, 'request', side_effect=response) as http,
                  measure.server(args, root/'arm', 'evidence') as endpoint,
                  ThreadPoolExecutor(1) as pool):
                _, (row,) = measure.batch(
                    pool, endpoint, [dict(prompt='question', accepted=['yes'], max_tokens=8)], None)
            self.assertTrue(row['ok'])
            self.assertEqual(row['prompt_tokens'], 21)
            argv = spawn.call_args.args[0]
            env = spawn.call_args.kwargs['env']
            self.assertNotIn(endpoint.api_key, argv)
            self.assertNotIn('NINFERNO_PROJECTION_RECORD', env)
            self.assertNotIn('NINFERNO_GRAPH_RECORD', env)
            self.assertEqual(http.call_count, 3)

    def test_http_sends_auth_without_changing_request_paths(self):
        connection = Mock()
        response = connection.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{}'
        with patch.object(measure.http.client, 'HTTPConnection', return_value=connection):
            measure.request(1234, api_key='key')
            measure.request(1234, b'{}', api_key='key')
        self.assertEqual(connection.request.call_args_list, [
            call('GET', '/v1/models', headers={'Authorization': 'Bearer key'}),
            call('POST', '/v1/chat/completions', b'{}',
                 {'Authorization': 'Bearer key', 'Content-Type': 'application/json'}),
        ])


if __name__ == '__main__':
    unittest.main()
