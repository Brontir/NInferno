"""Offline checks. Pass --host ninferno_route_analyzer_host --arch 89 for native menus."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import prepare as prep
import race

BOARDS = {86: ('ga102', 82, 0x2204), 89: ('ad104', 60, 0x2782), 120: ('gb203', 84, 0x2c02)}
PROBLEM = 'routes.q4k allowa8 add 4096x4096 of 4096 ggml_blocks_v1 speed'
STOCK = 'r8.w4r1'
KEY = ('q4k', 'a8', 'add', 4096, 4096)
REPO = 'org/fixture'
DEVICE = 'GPU-00000000-0000-0000-0000-000000000001'
OTHER_DEVICE = 'GPU-00000000-0000-0000-0000-000000000002'
RUN = subprocess.run


def event(arch=89):
    chip, sms, pci = BOARDS[arch]
    fields = {'schema': 'ninferno-fingerprint/1', 'options.maintainer.route_policy': 'evidence',
              'facts.cc_major': arch // 10, 'facts.cc_minor': arch % 10, 'build.arch': arch,
              'facts.chip': chip, 'facts.sms': sms, 'facts.pci_device_id': pci,
              'routes.problems': 1, PROBLEM: f'1-16 {STOCK}; prefill 512 scalar'}
    return dict(event='server_start', environment=dict(gpu_uuid=DEVICE), decision=dict(
        canonical=''.join(f'{k}\t{v}\n' for k,v in fields.items())))


class Prepare(unittest.TestCase):
    host, arch = None, None

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stock = self.root/'stock'
        (self.stock/'tuner').mkdir(parents=True)
        (self.stock/'tuner/dense_tune.json').write_bytes(b'{}\n')
        (self.stock/'private.log').write_text('not route data')
        self.target = self.root/'output'
        self.passes = []
        log = self.root/'startup.jsonl'
        log.write_bytes(prep.encode(event()))
        self.inv = prep.startup(log)
        self.tuner_device = DEVICE

    def fake_tuner(self, args, **kwargs):
        # Exercise the actual request serialization, CSV validation and reversed pass.
        self.assertEqual(args[1:3], ['route-tune', '--measure-only'])
        self.assertEqual(args[-6:], ['--samples', '7', '--graph', '1', '--rotate', '1'])
        # The tuner visits problems in order of first appearance. Token width
        # and route distinguish probes within a problem, not the problems.
        problems = {}
        for line in args[3].read_text().splitlines():
            fields = line.split()
            problem = tuple(fields[:-2])
            problems.setdefault(problem, []).append(line)
        lines = [line for probes in problems.values() for line in probes]
        self.passes.append(lines)
        board = self.inv['board']
        with args[5].open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow('format compute epilogue n k T route run device pci_device_id samples '
                            'median_us protocol calls'.split())
            for line in lines:
                fields = line.split()
                # T1 ties, so keep the first candidate. T4 prefers stock only on aggregate.
                us = 7 if fields[-2]=='1' else ([10, 2][(len(self.passes)-1) % 2] if fields[-1]==STOCK else 8)
                writer.writerow([*fields, len(self.passes),
                                 f"{board['chip']}:{board['sms']}sm {self.tuner_device}",
                                 board['pci_id'], 7, us, 'graph', 16])
        return subprocess.CompletedProcess(args, 0)

    def test_five_and_race_without_transfer_or_model_name(self):
        menu = ['ggml_vec', 'r8.w8r2', 'r8.w4r2', 'r8.w4r4', 'r8.w2r4', STOCK]
        for mode, passes in [('five', 2), ('race', 4)]:
            self.passes.clear()
            with self.subTest(mode=mode), patch.object(prep, 'candidates', return_value={(*KEY,1):menu}), \
                    patch.object(prep, 'DB', self.root/'absent.db'), \
                    patch.object(subprocess, 'run', self.fake_tuner):
                result = prep.fit(Path('server'), self.inv, [1], None, **{mode:True})
            self.assertEqual(len(self.passes), passes)
            self.assertEqual(result['search'], mode)
            self.assertIsNone(result['database_sha256'])
            for i in range(0, passes, 2):
                self.assertEqual(self.passes[i], self.passes[i+1][::-1])
            row, = result['rows']
            self.assertEqual(row['options'], [menu[0], STOCK, *menu[1:4]] if mode=='five' else menu)
            self.assertIn(row['winner'], row['options'])
            if mode=='race':
                self.assertEqual(set(row['confirmation']), set(menu))
        with self.assertRaisesRegex(ValueError, 'single search'):
            prep.fit(Path('server'), self.inv, [1], None, race=True, five=True)

    def test_reverse_native_problem_and_probe_orders(self):
        sizes = (1024, 2048, 3072, 4096)
        routes = {PROBLEM.replace('4096x', f'{n}x').replace('of 4096', f'of {n}'):
                  self.inv['routes'][PROBLEM] for n in sizes}
        inv = dict(self.inv, routes=routes, problems=len(routes))
        menu = ['ggml_vec', STOCK]
        for width, strategy in (([1], 'exhaustive'), ([1, 4], 'five'),
                                ([1, 4], 'race'), ([1, 4], 'adaptive')):
            with self.subTest(width=width, strategy=strategy):
                self.passes.clear()
                candidates = {(*KEY[:3], n, KEY[4], t): menu for n in sizes for t in width}
                with patch.object(prep, 'candidates', return_value=candidates), \
                        patch.object(subprocess, 'run', self.fake_tuner):
                    result = prep.fit(Path('server'), inv, width, None, **{strategy: True})
                self.assertEqual(len(result['rows']), len(candidates))
                self.assertEqual(len(self.passes), 2 if strategy in ('five', 'exhaustive') else 4)
                for first, second in zip(self.passes[::2], self.passes[1::2], strict=True):
                    self.assertEqual(first, second[::-1])

    def test_noise_and_outlier(self):
        first = {'a':[5,10], 'b':[5.05,10.1], 'c':[20,40], 'd':[5.08,10.16]}
        self.assertEqual(race.advance(first), ['a','b','d'])
        second = {'a':[5,190], 'b':[5.05,10.1], 'd':[5.08,10.16]}
        self.assertEqual(race.decide(first, second), 'a')
        with self.assertRaisesRegex(ValueError, 'finalists changed'):
            race.decide(first, {'b':[5,10]})
        for bad in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                race.scores({'x':[bad, 5]})
        with self.assertRaises(ValueError):
            race.scores({'x':[1.0,2.0], 'y':[3.0]})

    def test_unscored_preserves_native_admission(self):
        b = self.inv['board']
        ans = dict(chip=b['chip'], sms=b['sms'], shortlist=['ggml_vec',STOCK],
                   shortlist_candidates=[STOCK,'future.kernel.42'])
        key = (*KEY,1)
        def run(*args, **kwargs):
            self.assertTrue(json.loads(kwargs['input'])['shortlist_candidates'])
            return subprocess.CompletedProcess(args, 0, stdout=prep.encode(ans))
        with patch.object(subprocess, 'run', run):
            self.assertEqual(prep.candidates(Path('server'), b, [key], unscored=True)[key],
                             [STOCK,'future.kernel.42'])
            for invalid in (None, ['a','a'], ['x y'], ['q\nnew'], ['--flag']):
                ans['shortlist_candidates'] = invalid
                with self.assertRaisesRegex(ValueError,'native measurement menu'):
                    prep.candidates(Path('server'), b, [key], unscored=True)

    def test_no_prior_does_not_invent_prediction(self):
        menu = ['future.kernel.42', STOCK]
        board = self.inv['board']
        resp = dict(chip=board['chip'], sms=board['sms'], shortlist=[], shortlist_candidates=menu)
        def run(args, **kw):
            if args[1]=='route-analyzer':
                return subprocess.CompletedProcess(args, 0, stdout=prep.encode(resp))
            return self.fake_tuner(args, **kw)
        with patch.object(subprocess, 'run', run):
            cal = prep.fit(Path('server'), self.inv, [1], None, five=True)
            row, = cal['rows']
            self.assertIsNone(row['relative'])
            self.assertEqual(row['scored_count'], 0)
            self.assertEqual(row['options'], [STOCK, 'future.kernel.42'])
            self.assertEqual(row['winner'], STOCK)
            cal = prep.fit(Path('server'), self.inv, [1], None, race=True)
            self.assertIsNone(cal['rows'][0]['relative'])
            self.assertEqual(set(cal['rows'][0]['confirmation']), set(menu))
            prior = dict(self.inv, policy='relative', relative_masks={PROBLEM: 0})
            cal = prep.fit(Path('server'), self.inv, [1], None, prior, adaptive=True)
            row, = cal['rows']
            self.assertIsNone(row['relative'])
            self.assertEqual(row['stage'], 'confirmed')
            self.assertEqual(set(row['confirmation']), set(menu))
            self.assertEqual(row['probes'], row['times'])
            # All T1 times tie, so adaptive confirmation uses the route name.
            self.assertEqual(row['winner'], min(menu))

    def test_adaptive_checks_unscored_and_rescues_one_pass_leader(self):
        names = list('abcdefg')
        row = dict(legal=names, scored_count=6, evidence='f')
        self.assertEqual(race.probe_list(row), ['a','f','b','c','d','g'])
        balanced = {n:[10+i, 20+2*i] for i,n in enumerate(race.probe_list(row))}
        self.assertEqual(race.stable_choice(row, balanced), 'a')
        for change in ([11.01,22.02], [6,20], [20,10], [12,24]):
            self.assertIsNone(race.stable_choice(row, dict(balanced,a=change)))
        self.assertIsNone(race.stable_choice(row, dict(balanced,g=[5,10])))
        first = dict(a=[10,10], b=[11,11], c=[12,12], d=[13,13], e=[8,50])
        self.assertNotIn('e', race.advance(first))
        self.assertIn('e', race.protected_finalists(first))
        final = {n:[first[n][0]]*2 for n in race.protected_finalists(first)}
        self.assertEqual(race.confirm_choice(first, final), 'e')

    def test_adaptive_native_and_expanded(self):
        menu = ['ggml_vec', 'r8.w8r2', 'r8.w4r2', 'r8.w4r4', 'r8.w2r4', STOCK]
        with patch.object(prep, 'candidates', return_value={(*KEY,1):menu}), \
                patch.object(prep, 'DB', self.root/'absent.db'), \
                patch.object(subprocess, 'run', self.fake_tuner):
            result = prep.fit(Path('server'), self.inv, [1], None, adaptive=True)
        self.assertEqual(len(self.passes), 6)
        self.assertEqual(result['search'], 'adaptive')
        self.assertIsNone(result['database_sha256'])
        row, = result['rows']
        self.assertEqual(row['stage'], 'expanded')
        self.assertEqual(set(row['times']), set(menu))
        self.assertEqual(len(row['probes']), 5)
        self.assertIn(row['winner'], row['confirmation'])

    def test_device_without_prior(self):
        if not self.host or self.arch != 80:
            self.skipTest('requires native SM80 host selector')
        b = dict(cc=80, sms=108, chip='ga100', pci_id=0x20b0,
                 global_bytes=40 << 30, build_arch=80)
        keys = [('q4k','a8','store',4096,4096,t) for t in (1,4)]
        ranking = {}
        native = prep.candidates(self.host, b, keys, unscored=True, ranking=ranking)
        for k in keys:
            self.assertEqual(ranking[k], [])
            self.assertIn('ggml_vec', native[k])
            self.assertTrue(any(name.startswith('r8.') for name in native[k]))

    def test_native_unscored_menu(self):
        if not self.host or self.arch not in BOARDS:
            self.skipTest('requires --host and a supported --arch')
        b = prep.manifest.compact(event(self.arch))['board']
        keys = [('q8','a16','store',2048,4096,t) for t in (1,4)]
        build = {}
        relative = prep.candidates(self.host, b, keys, build=build)
        measured = prep.candidates(self.host, b, keys, unscored=True)
        stale = build['relative_fit'] != {'active'}
        if stale:
            self.assertEqual(build['relative_fit'], {'stale'})
            print('Relative model stale. Checked the unranked native menu.', file=sys.stderr)
        for k in keys:
            # A stale fit ranks nothing and leaves the whole native menu to measure.
            self.assertEqual(bool(relative[k]), not stale)
            self.assertTrue(measured[k])
            self.assertEqual(measured[k][:len(relative[k])], relative[k])
            self.assertEqual(any('.c' in n for n in measured[k]), self.arch==120)

    def test_exhaustive_runs_without_database_or_repo(self):
        menu = ['ggml_vec', 'r8.w8r2', 'r8.w4r2', STOCK]
        with patch.object(prep, 'candidates', return_value={(*KEY,4):menu}), \
                patch.object(prep, 'DB', self.root/'absent.db'), \
                patch.object(subprocess, 'run', self.fake_tuner):
            result = prep.fit(Path('server'), self.inv, [4], None, exhaustive=True)
        self.assertIsNone(result['database_sha256'])
        self.assertEqual(result['search'], 'exhaustive')
        self.assertEqual(len(self.passes), 2)
        self.assertEqual(self.passes[0], self.passes[1][::-1])
        row, = result['rows']
        self.assertEqual(set(row['times']), set(menu))
        self.assertEqual(row['options'], menu)
        self.assertEqual(row['winner'], STOCK)
        prep.install(self.stock, self.target, result)
        self.assertEqual((self.target/'tuner/shortlist.json').read_bytes(), prep.table_bytes(result))

    def test_prepare_install_and_verify_both_widths(self):
        log = self.root/'log'
        log.write_text(json.dumps(event())+'\n{"event":"request"}\n')
        self.inv = prep.startup(log)
        def run(args, **kwargs):
            if args[1] == 'route-tune':
                return self.fake_tuner(args, **kwargs)
            self.assertEqual(args[1:], ['route-analyzer', '--execution', '--launch', 'graph'])
            queries = [json.loads(row) for row in kwargs['input'].splitlines()]
            self.assertEqual([(q['tokens'],q['lanes']) for q in queries], [(1,1),(4,4)])
            answer = dict(chip='ad104', sms=60, shortlist=['ggml_vec', STOCK, 'r8.w8r2'])
            return subprocess.CompletedProcess(args, 0, stdout=prep.encode(answer)*2)
        with patch.object(subprocess, 'run', run):
            result = prep.fit(Path('server'), self.inv, [1,4], REPO)
        self.assertEqual(len(self.passes), 2)
        self.assertEqual(self.passes[0], self.passes[1][::-1])
        self.assertEqual([r['winner'] for r in result['rows']], ['ggml_vec', STOCK])
        self.assertNotIn(DEVICE, json.dumps(result))
        prep.install(self.stock, self.target, result)
        payload = (self.target/'tuner/shortlist.json').read_bytes()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), result['sha256'])
        self.assertEqual(json.loads(payload), ['ninferno-shortlist/1', [89,60,0x2782,'ad104'],
                                              [[*KEY,1,'ggml_vec'], [*KEY,4,STOCK]]])
        self.assertEqual((self.target/'tuner/dense_tune.json').read_bytes(), b'{}\n')
        self.assertFalse((self.stock/'tuner/shortlist.json').exists())
        self.assertFalse((self.target/'private.log').exists())
        line = f'1-16 {STOCK}; one lane 1-1 ggml_vec, 2-16 {STOCK}; prefill 512 scalar'
        live = dict(self.inv, policy='shortlist', relative_masks={PROBLEM:0},
                    shortlist_source='shortlist.json sha256:'+result['sha256'],
                    shortlist_masks={PROBLEM:(1<<16)|(1<<35)}, routes={PROBLEM:line})
        prep.verify_loaded(live, result)
        for override in (dict(shortlist_source='shortlist.json sha256:'+'0'*64),
                         dict(shortlist_masks={PROBLEM:1<<16}),
                         dict(shortlist_masks={PROBLEM:(1<<16)|(1<<35)|(1<<17)}),
                         dict(shortlist_masks={PROBLEM:(1<<16)|(1<<35)|1}),
                         dict(relative_masks={PROBLEM:1<<4}),
                         dict(routes=self.inv['routes'])):
            with self.assertRaises(ValueError):
                prep.verify_loaded(dict(live, **override), result)

    def bound_fit(self, answers, model='a'*64):
        fields = event()
        fields['decision']['canonical'] += f'options.source_identity\t{model}\n'
        log = self.root/'bound.jsonl'
        log.write_bytes(prep.encode(fields))
        inv = prep.startup(log)
        def run(args, **kwargs):
            if args[1] == 'route-tune':
                return self.fake_tuner(args, **kwargs)
            self.assertTrue(all(json.loads(row)['shortlist_candidates']
                                for row in kwargs['input'].splitlines()))
            return subprocess.CompletedProcess(args, 0, stdout=b''.join(map(prep.encode, answers)))
        with patch.object(subprocess, 'run', run):
            return inv, prep.fit(Path('server'), inv, [1,4], REPO)

    def test_bound_table_names_the_kernel_build_and_model(self):
        answer = dict(chip='ad104', sms=60, shortlist=['ggml_vec', STOCK, 'r8.w8r2'],
                      shortlist_candidates=[STOCK], kernel_sha256='b'*64)
        inv, result = self.bound_fit([answer]*2)
        identity = dict(kernels='b'*64, model='a'*64)
        self.assertEqual((result['schema'], result['identity']), (prep.BOUND, identity))
        prep.install(self.stock, self.target, result)
        payload = (self.target/'tuner/shortlist.json').read_bytes()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), result['sha256'])
        self.assertEqual(json.loads(payload), ['ninferno-shortlist/2', [89,60,0x2782,'ad104'],
                                              [[*KEY,1,'ggml_vec'], [*KEY,4,STOCK]], identity])
        line = f'1-16 {STOCK}; one lane 1-1 ggml_vec, 2-16 {STOCK}; prefill 512 scalar'
        live = dict(inv, policy='shortlist', relative_masks={PROBLEM:0},
                    shortlist_source='shortlist.json sha256:'+result['sha256'],
                    shortlist_masks={PROBLEM:(1<<16)|(1<<35)}, routes={PROBLEM:line})
        prep.verify_loaded(live, result)
        for other in ('c'*64, None):
            with self.assertRaisesRegex(ValueError, 'model other than'):
                prep.verify_loaded(dict(live, source_identity=other), result)
        # The identity is part of the digested bytes. Dropping it is another table.
        self.assertNotEqual(prep.table_bytes(dict(result, identity=None)), payload)
        for forged in (dict(identity, kernels='B'*64), dict(identity, model='none'),
                       dict(model='a'*64), dict(identity, server='d'*64)):
            with self.assertRaisesRegex(ValueError, 'identity'):
                prep.table_bytes(dict(result, identity=forged))

    def test_table_binding_follows_what_the_binary_and_log_state(self):
        answer = dict(chip='ad104', sms=60, shortlist=['ggml_vec', STOCK, 'r8.w8r2'],
                      shortlist_candidates=[STOCK])
        # No source identity in the log (an artifact converted before it existed).
        _, result = self.bound_fit([dict(answer, kernel_sha256='b'*64)]*2, model='none:'+'0'*32)
        self.assertEqual(result['identity'], dict(kernels='b'*64))
        self.assertEqual(json.loads(prep.table_bytes(result))[3], dict(kernels='b'*64))
        # A binary that reports no kernel identity leaves the v1 table, bound to its board alone.
        for silent in (answer, dict(answer, kernel_sha256='')):
            self.passes.clear()
            _, result = self.bound_fit([silent]*2)
            self.assertEqual(result['schema'], prep.SCHEMA)
            self.assertNotIn('identity', result)
            self.assertEqual(json.loads(prep.table_bytes(result))[0], 'ninferno-shortlist/1')
        for answers, message in (
                ([dict(answer, kernel_sha256='b'*64), dict(answer, kernel_sha256='c'*64)], 'disagree'),
                ([dict(answer, kernel_sha256='b'*64), answer], 'disagree'),
                ([dict(answer, kernel_sha256='short')]*2, 'malformed dense kernel')):
            with self.assertRaisesRegex(ValueError, message):
                self.bound_fit(answers)

    def test_reject_unsafe_install_and_corrupt_payload(self):
        result = dict(board=self.inv['board'], rows=[], sha256='bad')
        for path in (self.stock, self.stock/'new', self.target):
            with self.assertRaisesRegex(ValueError, 'checksum' if path==self.target else 'fresh directory'):
                prep.install(self.stock, path, result)
        self.assertFalse(self.target.exists())
        self.assertFalse((self.stock/'new').exists())

    def test_no_timing_for_unmatched_or_ineligible_inputs(self):
        observed = dict(self.inv, policy='relative', relative_masks={PROBLEM:0})
        with patch.object(subprocess, 'run', side_effect=AssertionError('unexpected process')):
            with self.assertRaisesRegex(ValueError, 'unmatched'):
                prep.fit(Path('server'), self.inv, [1], REPO, dict(observed, inputs_sha256='other'))
            with self.assertRaisesRegex(ValueError, 'unmatched'):
                prep.fit(Path('server'), self.inv, [1], REPO, dict(observed, gpu_uuid=OTHER_DEVICE))
            for identity in (None, '', 'not-a-uuid'):
                with self.assertRaisesRegex(ValueError, 'startup GPU UUID'):
                    prep.fit(Path('server'), dict(self.inv, gpu_uuid=identity), [1], REPO)
            with self.assertRaisesRegex(ValueError, 'native build'):
                prep.fit(Path('server'), dict(self.inv,board=dict(self.inv['board'], build_arch=86)), [1], REPO)
            self.assertFalse(prep.fit(Path('server'), dict(self.inv,protected=True), [1], REPO)['rows'])
            with patch.object(prep, 'candidates', return_value={(*KEY,1):[STOCK,'ggml_vec']}):
                result = prep.fit(Path('server'), self.inv, [1], REPO, observed)
            self.assertFalse(result['rows'])
            self.assertEqual(result['skipped'], [[PROBLEM, 1, 'no shared admitted list']])

    def test_refuses_a_same_sku_tuner_on_another_gpu(self):
        self.tuner_device = OTHER_DEVICE
        menu = {(*KEY,1): [STOCK, 'ggml_vec']}
        with patch.object(prep, 'candidates', return_value=menu), \
                patch.object(subprocess, 'run', self.fake_tuner):
            with self.assertRaisesRegex(ValueError, 'GPU mismatch') as error:
                prep.fit(Path('server'), self.inv, [1], None, exhaustive=True)
        self.assertEqual(len(self.passes), 1)
        self.assertNotIn(OTHER_DEVICE, str(error.exception))

    def test_corrupt_measurement_aborts_calibration(self):
        for reason, field, value in (('GPU mismatch', 'pci_device_id', '0x2204'),
                                     ('mixed protocols', 'median_us', 'nan'),
                                     ('mixed protocols', 'calls', '32'),
                                     ('reused run', 'run', '1')):
            self.passes.clear()
            def run(args, **kwargs):
                proc = self.fake_tuner(args, **kwargs)
                if len(self.passes) == 2:
                    path = args[5]
                    with path.open(newline='') as f:
                        header, *rows = csv.reader(f)
                    for row in rows:
                        row[header.index(field)] = value
                    with path.open('w', newline='') as f:
                        csv.writer(f).writerows([header, *rows])
                return proc
            with self.subTest(field=field), patch.object(subprocess, 'run', run), \
                    patch.object(prep, 'candidates', return_value={(*KEY,1):[STOCK,'ggml_vec']}):
                with self.assertRaisesRegex(ValueError, reason):
                    prep.fit(Path('server'), self.inv, [1], REPO)

    def test_compiled_host_inventory(self):
        if not self.host or self.arch not in BOARDS:
            self.skipTest('requires --host and a supported --arch')
        log = self.root/'native.jsonl'
        log.write_bytes(prep.encode(event(self.arch)))
        self.inv = prep.startup(log)
        def run(args, **kwargs):
            return RUN(args, **kwargs) if args[1]=='route-analyzer' else self.fake_tuner(args, **kwargs)
        build = {}
        prep.candidates(self.host, self.inv['board'], [(*KEY,1)], build=build)
        if build['relative_fit'] != {'active'}:
            # The donor search has no ranked head to time. It must say why, and a native
            # search must still prepare a table bound to this build.
            self.assertEqual(build['relative_fit'], {'stale'})
            with patch.object(subprocess, 'run', run):
                with self.assertRaisesRegex(ValueError, 'relative fit is stale'):
                    prep.fit(self.host, self.inv, [1,4], REPO)
                self.assertEqual(self.passes, [])
                result = prep.fit(self.host, self.inv, [1,4], None, exhaustive=True)
            self.assertEqual([r['key'] for r in result['rows']], [[*KEY,1],[*KEY,4]])
            self.assertEqual((result['schema'], result['relative_fit']), (prep.BOUND, 'stale'))
            self.assertRegex(result['identity']['kernels'], r'^[0-9a-f]{64}$')
            self.assertTrue(all(r['relative'] is None and STOCK in r['options']
                                for r in result['rows']))
            print('Relative model stale. Checked the refusal and a native search.',
                  file=sys.stderr)
            return
        with patch.object(subprocess, 'run', run):
            result = prep.fit(self.host, self.inv, [1,4], REPO)
        self.assertEqual([r['key'] for r in result['rows']], [[*KEY,1],[*KEY,4]])
        self.assertEqual(len(self.passes), 2)
        # The compiled analyzer names its dense kernels, so the table is bound to this build.
        # The fixture log names no model.
        self.assertEqual(result['schema'], prep.BOUND)
        self.assertEqual(result['identity'].keys(), {'kernels'})
        self.assertRegex(result['identity']['kernels'], r'^[0-9a-f]{64}$')
        for row in result['rows']:
            self.assertEqual(row['relative'], row['legal'][0])
            self.assertIn(STOCK, row['options'])
            self.assertTrue(set(row['options']) < set(row['legal']))
            self.assertLessEqual(len(row['options']), 3)
            self.assertEqual(row['winner'], row['relative'] if row['key'][-1]==1 else STOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--host', type=Path)
    parser.add_argument('--arch', type=lambda s: int(s.removesuffix('a')))
    args, rest = parser.parse_known_args()
    Prepare.host, Prepare.arch = args.host, args.arch
    unittest.main(argv=[__file__, *rest])
