"""CPU-only tests for the explicit route race. Never invoke a GPU tuner."""
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'bench'))
import race_front
import route_race as race
import check_relative_selector as replay


A = 'rmma.m1.n1.w1x4'
B = 'rmma.m1.n1.w1x8'
C = 'w4a8.32x128'
D = 'ggml_mmq'
QUERY = dict(pci_id=0x2782, format='q4k', n=4096, k=4096, tokens=24)
KEY = ('q4k', 'a8', 'store', 4096, 4096, 24)
HEADER = 'format compute epilogue n k T route median_us run device protocol calls samples pci_device_id'.split()
DIGEST = 'a' * 64


class RaceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.queries = self.root / 'input.jsonl'
        self.out = self.root / 'result'

    def args(self, rows, **kw):
        self.queries.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
        args = dict(input=self.queries, output=self.out, tuner='lab', launch='graph', samples=7,
                    k=6, analyzer=None, relative=False, serve=False, plan_only=False, stable=False,
                    explore=False, fit_races=False, round=False, round_before_bytes=None)
        return race.argparse.Namespace(**dict(args, **kw))

    def test_bad_queries(self):
        for row in [[], {}, dict(QUERY, tokens=0), dict(QUERY, tokens=33), dict(QUERY, n=True),
                    dict(QUERY, k=-1), dict(QUERY, policy='a4'), dict(QUERY, pci_id=0),
                    dict(QUERY, lanes=2), dict(QUERY, format='q4k\nx'), dict(QUERY, prefill=True),
                    dict(QUERY, shortlist=[A, A]), dict(QUERY, shortlist='abc'),
                    dict(QUERY, shortlist=['unknown']), dict(QUERY, policy='a16', shortlist=[D]),
                    dict(QUERY, tokens=16, shortlist=[C]), dict(QUERY, tokens=4, shortlist=[D]),
                    dict(QUERY, shortlist=['bad route']), dict(QUERY, shortlist=[])]:
            with self.subTest(row=row), self.assertRaises((ValueError, KeyError)):
                race.run(self.args([row]))
        for rows in [[], [QUERY, QUERY], [QUERY, dict(QUERY, n=42, pci_id=0x2204)]]:
            with self.assertRaises(ValueError):
                race.run(self.args(rows))

    def test_admission_and_static_features(self):
        def row(name, price, **kw):
            return dict(dict(route=name, executed=name, workspace_required=0,
                             finite_launch_ns=price), **kw)
        candidates = [row(A, 100), row(B, 103), row(D, 101), row(C, 80),
                      row('r8.w4r1', 10), row('rmma.invalid', 1, executed=A),
                      row('rmma.short', 2, reason='insufficient_workspace')]
        answer = dict(sms=60, comparison=dict(candidates=candidates))
        names = race.from_analysis(KEY, answer, False)
        self.assertEqual(set(names), {A, B, C, D})
        answer.update(selected=B, authority='anything', pci_id=1)
        candidates.reverse()
        self.assertEqual(race.from_analysis(KEY, answer, False), names)
        self.assertEqual(set(race.from_analysis(('q4k','a16','store',4096,4096,4),
                                                answer, False)), {A, B})
        self.assertEqual(race.from_analysis(KEY, {'shortlist':[B,A]}, True), [B,A])
        with self.assertRaises(ValueError):
            race.from_analysis(KEY, {'shortlist':[]}, True)

    def test_plan_only_and_native_shortlist(self):
        def analyzer(cmd, **kwargs):
            self.assertIn('--execution', cmd)
            self.assertTrue(json.loads(kwargs['input'])['relative'])
            line = json.dumps(dict(launch='graph', shortlist=[B,A,C]))
            return subprocess.CompletedProcess(cmd, 0, stdout=line+'\n')
        args = self.args([QUERY], relative=True, analyzer='host', k=2, plan_only=True)
        with patch.object(race.subprocess, 'run', side_effect=analyzer) as run:
            self.assertTrue(race.run(args)['plan_only'])
            self.assertEqual(run.call_count, 1)
        result = json.loads((self.out/'shortlist.jsonl').read_text())
        self.assertEqual(result['shortlist'], [B,A])
        with self.assertRaises(ValueError):
            race.run(self.args([result], plan_only=True))

    def test_exploration_retains_unpriced_schedules_and_distinct_families(self):
        cluster = B + '.c8'
        extra = dict(route=cluster, executed=cluster, workspace_required=0,
                     reason='unpriced_execution')
        comparison = dict(candidates=[extra, extra, dict(extra, route='tiled.128x128'),
                                      dict(extra, route='r8.w4r1', executed='r8.w4r1')])
        self.assertEqual(race.explore(KEY, [A, B, D, C], comparison, 1),
                         [A, D, C, cluster])
        args = self.args([QUERY], relative=True, analyzer='host', k=1, plan_only=True,
                         explore=True)
        answer = dict(launch='graph', shortlist=[A, B, D, C], comparison=comparison)
        reply = subprocess.CompletedProcess(['host'], 0, stdout=json.dumps(answer)+'\n')
        with patch.object(race.subprocess, 'run', return_value=reply) as run:
            race.run(args)
            self.assertTrue(json.loads(run.call_args.kwargs['input'])['compare'])
        frozen = json.loads((self.out/'shortlist.jsonl').read_text())
        self.assertEqual(frozen['shortlist'], [A, D, C, cluster])
        with self.assertRaises(ValueError):
            race.prepare(args, 0x2782, {KEY: [A]})

    def test_selection_and_noise(self):
        self.assertEqual(race.finalists([A, B, C], {A:12, B:10, C:9}), [B, C])
        self.assertEqual(race.finalists([A, B, C, D], {A:10, B:15, C:16, D:17}), [])
        self.assertEqual(race.decide([A, B], {A:10, B:8}, {A:10, B:20}), (A, [B]))
        self.assertEqual(race.decide([A, B], {A:10, B:9.99}, {A:10, B:9.99}), (A, []))

    def test_ring_policy_and_width_in_a_standalone_plan(self):
        for name in ('ring', 'ring.rows'):
            self.assertTrue(race.eligible((*KEY[:-1], 64), name))
            self.assertFalse(race.eligible((*KEY[:-1], 65), name))
            self.assertFalse(race.eligible(('q4k', 'a16', *KEY[2:]), name))
        self.assertTrue(race.eligible(('q4k', 'a16', 'store', 4096, 4096, 128), 'ring.exact'))
        self.assertFalse(race.eligible(KEY, 'ring.unknown'))

    def test_fit_races_take_new_families_only_from_native_admission(self):
        menu = [A, 'future.tile']
        args = self.args([dict(QUERY, shortlist=menu)], fit_races=True, analyzer='host', plan_only=True)
        with patch.object(race.subprocess, 'run') as run:
            def answer(names):
                run.return_value.stdout = json.dumps(dict(
                    launch='graph', fit_arch=89, fit_kernel_sha256=DIGEST, fit_candidates=names))
            answer([A, B])
            with self.assertRaisesRegex(ValueError, 'differs from'):
                race.run(args)
            answer([A, 'bad name'])
            with self.assertRaisesRegex(ValueError, 'distinct route names'):
                race.run(args)
            answer([A, A])
            with self.assertRaisesRegex(ValueError, 'distinct route names'):
                race.run(args)
            answer(menu)
            self.assertEqual(race.run(args)['cases'], 1)
        self.assertEqual(json.loads((self.out / 'shortlist.jsonl').read_text())['shortlist'], menu)

    def test_scoring_pass_is_blind(self):
        case = dict(query=QUERY, stock=A, times_us={A: [12, 12, 4], B: [8, 8, 9], C: [9, 9, 6]})
        first = replay.evaluate(case, [A, B, C])
        self.assertEqual((first['best'], first['relative'], first['race']), (4, 4, 9))
        # Reverse the third pass and rescale both earlier passes. The choice stays B.
        case['times_us'] = {A: [24, 24, 20], B: [16, 16, 10], C: [18, 18, 1]}
        second = replay.evaluate(case, [A, B, C])
        self.assertEqual((second['best'], second['relative'], second['race']), (1, 20, 10))
        with self.assertRaises(ValueError):
            replay.evaluate(case, [A, B, C, D])
        case['times_us'][A] = [2, 1]
        with self.assertRaises(ValueError):
            replay.evaluate(case, [A, B])

    def test_a_build_is_scored_by_the_route_it_serves(self):
        def order(**answer):
            answer = dict(dict(relative_fit='active', authority='relative', executed=A,
                               shortlist=[A, B]), **answer)
            with patch.object(replay.subprocess, 'run') as run:
                run.return_value.stdout = json.dumps(answer) + '\n'
                return list(replay.native('host', [dict(query=QUERY)]))
        self.assertEqual(order(), [[A, B]])
        # The ranking leaves the call: the walk's route first, whatever the list holds of it.
        self.assertEqual(order(authority='analyzer', executed=B), [[B, A]])
        self.assertEqual(order(authority='route-table', executed=D), [[D, A, B]])
        self.assertEqual(order(authority='analyzer', executed=C, shortlist=[]), [[C]])
        with self.assertRaisesRegex(ValueError, 'demoted'):
            order(executed=B)
        with self.assertRaisesRegex(ValueError, 'no active fit'):
            order(relative_fit='stale')

    def test_untimed_calls_keep_their_denominator_and_can_be_raced(self):
        path = self.root / 'sweep.gz'
        first = dict(board='4070ti', arch=89, group='body', query=QUERY, stock=A,
                     order=[A, B], times_us={A: [3, 3, 3], B: [4, 4, 4]})
        second = dict(first, board='4060ti', query=dict(QUERY, pci_id=0x2805, tokens=16))
        with gzip.open(path, 'wt') as file:
            for case in (first, second):
                print(json.dumps(case), file=file)
        with patch.object(replay, 'native', return_value=[[A, B], [D, B]]):
            report = replay.replay(path, {89: 'host'}, self.out)
        self.assertEqual((report['total'], report['scored'], report['untimed']), (2, 1, 1))
        self.assertEqual(report['groups']['all']['relative']['cases'], 1)
        self.assertEqual(report['untimed_routes'], {D: 1})
        self.assertEqual(report['coverage']['board']['4060ti'], dict(total=1, scored=0, untimed=1))
        self.assertEqual(report['coverage']['tokens'][16], dict(total=1, scored=0, untimed=1))
        self.assertEqual(report['coverage']['format']['q4k'], dict(total=2, scored=1, untimed=1))
        self.assertEqual(list(self.out.iterdir()), [self.out / '2805.jsonl'])
        pci, queries = race.read_queries(self.out / '2805.jsonl')
        self.assertEqual((pci, list(queries)), (0x2805, [(*KEY[:-1], 16)]))
        with patch.object(replay, 'native', return_value=[[D], [D]]):
            empty = replay.replay(path, {89: 'host'})
        self.assertEqual((empty['scored'], empty['groups'], empty['untimed']), (0, {}, 2))

    def test_untimed_winner_cannot_hide_a_broken_sweep(self):
        path = self.root / 'sweep.gz'
        with gzip.open(path, 'wt') as file:
            print(json.dumps(dict(board='4070ti', arch=89, group='body', query=QUERY, stock=A,
                                  order=[A], times_us={A: [1, 2]})), file=file)
        with patch.object(replay, 'native', return_value=[[D]]):
            with self.assertRaisesRegex(ValueError, 'three positive'):
                replay.replay(path, {89: 'host'}, self.out)
        self.assertFalse(self.out.exists())

    def test_reverse_and_independent_retry(self):
        class FakeLab:
            def measure(inner, phase, plan):
                planned = {"screen": [A, B, C], "screen-reverse": [C, B, A],
                           "screen-retry": [A, C]}
                self.assertEqual(plan, {KEY: planned[phase]})
                values = {"screen": {A: 10, B: 12, C: 15},
                          "screen-reverse": {C: 25, B: 12.2, A: 18},
                          "screen-retry": {A: 10.1, C: 20}}
                return {KEY: values[phase]}

        measured, noisy, count = race.repeated(FakeLab(), "screen", {KEY: [A, B, C]}, True)
        self.assertEqual(measured[KEY], {A: 10.1, B: 12.1, C: 20})
        self.assertEqual(noisy[KEY], [C])
        self.assertEqual(count, 8)

    def test_summed_time_regret_and_noise_floor(self):
        other = (*KEY[:3], 256, 256, 24)
        forward = {KEY: {A: 100., B: 101.}, other: {A: 1., B: 1.5}}
        reverse = {KEY: {A: 102., B: 100.}, other: {A: 1., B: 1.5}}
        floor = race.noise_floor(forward, reverse)
        # The forward winner A costs 102 where the reverse pass has B at 100.
        self.assertAlmostEqual(floor['oracle_mean_regret_pct'], 1)
        self.assertAlmostEqual(floor['oracle_summed_time_regret_pct'], 100 * (103 / 101 - 1))
        self.assertAlmostEqual(floor['repeat_median_pct'], 50 * race.math.log(1.01))
        self.assertAlmostEqual(floor['repeat_p95_pct'], 100 * race.math.log(1.02))

        times = {'screen': {A: 12., B: 8.}, 'screen-reverse': {A: 12., B: 8.},
                 'confirm': {A: 12., B: 8.}, 'confirm-reverse': {A: 12., B: 8.},
                 'verify': {A: 100., B: 101.}, 'verify-reverse': {A: 102., B: 100.}}

        def tuner(cmd, **_):
            plan = Path(cmd[cmd.index('--measure-only')+1])
            rows = [dict(zip(HEADER, line.split()+[times[plan.stem][line.split()[-1]], plan.stem,
                                                   'fixture', 'graph', 2, 7, '0x2782'], strict=True))
                    for line in plan.read_text().splitlines()]
            with Path(cmd[cmd.index('--routes-out')+1]).open('w', newline='') as fp:
                writer = csv.DictWriter(fp, fieldnames=HEADER)
                writer.writeheader()
                writer.writerows(rows)

        args = self.args([dict(QUERY, shortlist=[A, B])], stable=True)
        with patch.object(race.subprocess, 'run', side_effect=tuner):
            summary = race.run(args)
        # B was chosen. Merged medians put it at 100.5 against A at 101.
        self.assertEqual((summary['mean_regret_pct'], summary['summed_time_regret_pct']), (0, 0))
        floor = summary['noise_floor']
        self.assertAlmostEqual(floor['oracle_mean_regret_pct'], 2)
        self.assertAlmostEqual(floor['repeat_p95_pct'], 100 * race.math.log(1.02))

    def fake_tuner(self, cmd, mutate=None, fit=False, **_):
        self.assertNotIn('--out', cmd)
        self.assertNotIn('--shapes', cmd)
        plan = Path(cmd[cmd.index('--measure-only')+1])
        output = Path(cmd[cmd.index('--routes-out')+1])
        phase = plan.stem
        times = {'screen':{A:12., B:8., C:10.}, 'confirm':{B:8.1,C:10.2},
                 'verify':{A:4., B:8., C:10.},
                 # A fit times both orders, and a third time where the two disagree.
                 'fit':{A:4., B:8., C:10.}, 'fit-reverse':{A:4.1, B:8., C:12.},
                 'fit-retry':{C:20.}}[phase]
        if phase == 'verify':
            pick = json.loads((output.parent/'choices.jsonl').read_text())
            self.assertEqual(pick['route'], B)
        rows = []
        for line in plan.read_text().splitlines():
            fields = line.split()
            rows.append(dict(zip(HEADER, fields+[times[fields[-1]],phase,'fixture','graph',2,7,
                                                 '0x2782'],strict=True)))
        header = HEADER
        if fit:
            self.assertEqual(cmd[cmd.index('--fit-races') + 1], '1')
            header = HEADER + ['fit_arch', 'fit_kernel_sha256']
            for row in rows:
                row.update(fit_arch=89, fit_kernel_sha256=DIGEST)
        if mutate:
            mutate(phase, rows)
        with output.open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)

    def test_independent_verification(self):
        args = self.args([dict(QUERY, shortlist=[A,B,C])])
        with patch.object(race.subprocess, 'run', side_effect=self.fake_tuner) as run:
            summary = race.run(args)
            self.assertEqual(run.call_count, 3)
        self.assertEqual(summary['selection_probes'], 5)
        self.assertEqual(summary['verification_probes'], 3)
        self.assertEqual(summary['exact'], 0)
        self.assertAlmostEqual(summary['summed_time_regret_pct'], 100)
        self.assertIsNone(summary['noise_floor'])
        final = json.loads((self.out/'verified.jsonl').read_text())
        self.assertEqual((final['route'],final['fastest_verified']), (B,A))
        self.assertEqual(final['regret_pct'], 100)
        self.assertFalse((self.out/'fit-races.jsonl.gz').exists())

    def fit_analyzer(self, cmd, **kw):
        requests = [json.loads(line) for line in kw['input'].splitlines()]
        for request in requests:
            self.assertTrue(request['relative'] and request['fit_candidates'])
            self.assertEqual(request['features_for'], [])
        row = dict(launch='graph', fit_arch=89, fit_kernel_sha256=DIGEST,
                   shortlist=[], fit_candidates=[A, B, C])
        return subprocess.CompletedProcess(cmd, 0, stdout=(json.dumps(row)+'\n')*len(requests))

    def test_fit_races_export_all_independent_medians(self):
        args = self.args([QUERY], fit_races=True, analyzer='host', k=1)

        def runner(cmd, **kw):
            if cmd[0] == 'host':
                return self.fit_analyzer(cmd, **kw)
            return self.fake_tuner(cmd, fit=True, **kw)

        with patch.object(race.subprocess, 'run', side_effect=runner) as run:
            summary = race.run(args)
            # The analyzer, then the two orders and the retry. No screen, no confirmation.
            self.assertEqual(run.call_count, 4)
        self.assertEqual((summary['cases'], summary['fit_probes'], summary['unstable_routes']),
                         (1, 7, 1))
        self.assertFalse((self.out/'choices.jsonl').exists())
        with gzip.open(self.out/'fit-races.jsonl.gz', 'rt', encoding='utf-8') as file:
            rows = list(map(json.loads, file))
        self.assertEqual(rows, [dict(query=dict(QUERY, policy='a8', epilogue='store'), arch=89,
                                     fit_kernel_sha256=DIGEST, protocol='graph', calls=2, samples=7,
                                     device='fixture', times_us={A:4.05, B:8., C:12.},
                                     unstable=[C])])

    def test_fit_races_record_single_call_flush(self):
        args = self.args([QUERY], fit_races=True, analyzer='host')

        def runner(cmd, **kw):
            if cmd[0] == 'host':
                return self.fit_analyzer(cmd, **kw)

            def flush(_, rows):
                for row in rows:
                    row.update(protocol='flushed', calls=1)

            return self.fake_tuner(cmd, fit=True, mutate=flush, **kw)

        with patch.object(race.subprocess, 'run', side_effect=runner):
            race.run(args)
        with gzip.open(self.out/'fit-races.jsonl.gz', 'rt', encoding='utf-8') as file:
            row = json.loads(file.readline())
        self.assertEqual((row['protocol'], row['calls']), ('flushed', 1))

    def test_fit_races_reject_unverified_measurement_identity(self):
        for i, bad in enumerate([{}, {'fit_arch': 86}, {'fit_kernel_sha256': 'b'*64},
                                 {'fit_kernel_sha256': 'bad'}, {'protocol':'warm', 'calls':1},
                                 {'protocol':'flushed', 'calls':1}]):
            args = self.args([QUERY], fit_races=True, analyzer='host', output=self.root/str(i))

            def runner(cmd, **kw):
                if cmd[0] == 'host':
                    return self.fit_analyzer(cmd, **kw)

                def mutate(phase, rows):
                    if phase == 'fit-reverse':
                        rows[0].update(bad)

                return self.fake_tuner(cmd, fit=bool(bad), mutate=mutate, **kw)

            with self.subTest(bad=bad), patch.object(race.subprocess, 'run', side_effect=runner):
                with self.assertRaises(ValueError):
                    race.run(args)
                self.assertFalse((args.output/'fit-races.jsonl.gz').exists())

    def test_fit_races_require_full_native_menu(self):
        args = self.args([dict(QUERY, shortlist=[A, B])], fit_races=True, analyzer='host')
        with patch.object(race.subprocess, 'run', side_effect=self.fit_analyzer) as run:
            with self.assertRaisesRegex(ValueError, 'differs from the native fit menu'):
                race.run(args)
        self.assertEqual(run.call_count, 1)
        self.assertFalse(self.out.exists())

    def test_predecessor_requires_a_round_and_a_size(self):
        for size in (-1, 2**64, 3.5, True):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'unsigned'):
                race.run(self.args([QUERY], round=True, fit_races=True, round_before_bytes=size))
        with self.assertRaisesRegex(ValueError, 'requires --fit-races --round'):
            race.run(self.args([QUERY], fit_races=True, round_before_bytes=0))

    def test_fit_races_as_in_a_round(self):
        # The front an earlier race left, and every family of the menu it does not name.
        args = self.args([dict(QUERY, shortlist=[B])], fit_races=True, round=True, analyzer='host',
                         samples=3)
        times = {'round': {B: (8., .01), C: (10., .2)}, 'round-again': {C: (12., .01)}}

        def runner(cmd, **kw):
            if cmd[0] == 'host':
                return self.fit_analyzer(cmd, **kw)
            self.assertEqual(cmd[cmd.index('--round') + 1], '1')
            plan = Path(cmd[cmd.index('--measure-only') + 1])
            header = HEADER + ['fit_arch', 'fit_kernel_sha256', 'spread']
            extra = []
            if args.round_before_bytes is None:
                self.assertNotIn('--round-before-bytes', cmd)
            else:
                size = cmd[cmd.index('--round-before-bytes') + 1]
                self.assertEqual(size, str(args.round_before_bytes))
                if report != 'missing':
                    header.append('round_before_bytes')
                    extra = [0 if report == 'mismatch' and plan.stem == 'round-again' else size]
            with Path(cmd[cmd.index('--routes-out') + 1]).open('w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(header)
                for line in plan.read_text().splitlines():
                    us, spread = times[plan.stem][line.split()[-1]]
                    writer.writerow(line.split() + [us, plan.stem, 'fixture', 'round', 8, 3,
                                                    '0x2782', 89, DIGEST, spread] + extra)

        with patch.object(race.subprocess, 'run', side_effect=runner) as run:
            summary = race.run(args)
        self.assertEqual(run.call_count, 3)
        self.assertEqual((summary['fit_probes'], summary['unstable_routes']), (3, 1))
        with gzip.open(self.out/'fit-races.jsonl.gz', 'rt', encoding='utf-8') as file:
            row = json.loads(file.readline())
        self.assertEqual((row['protocol'], row['calls'], row['samples']), ('round', 8, 3))
        self.assertEqual((row['times_us'], row['unstable']), ({B: 8., C: 11.}, [C]))

        self.assertNotIn('round_before_bytes', row)
        self.assertNotIn('round_before_bytes', summary)
        report = 'ok'
        for size in (0, 1048576):
            args.output = self.root / str(size)
            args.round_before_bytes = size
            with patch.object(race.subprocess, 'run', side_effect=runner):
                self.assertEqual(race.run(args)['round_before_bytes'], size)
            with gzip.open(args.output / 'fit-races.jsonl.gz', 'rt', encoding='utf-8') as file:
                self.assertEqual(json.loads(file.readline())['round_before_bytes'], size)
        for report in ('missing', 'mismatch'):
            args.output = self.root / report
            with patch.object(race.subprocess, 'run', side_effect=runner):
                with self.assertRaisesRegex(ValueError, 'wrong predecessor size'):
                    race.run(args)
        args.round_before_bytes = None

        # Other work lengthened the rows without the call: the second run's time stands, unstable.
        times = {'round': {B: (8., .01), C: (-1., -2.)}, 'round-again': {C: (12., .01)}}
        args.output = self.root/'disturbed'
        with patch.object(race.subprocess, 'run', side_effect=runner):
            race.run(args)
        with gzip.open(args.output/'fit-races.jsonl.gz', 'rt', encoding='utf-8') as file:
            row = json.loads(file.readline())
        self.assertEqual((row['times_us'], row['unstable']), ({B: 8., C: 12.}, [C]))
        times['round-again'][C] = (-1., .01)
        args.output = self.root/'disturbed twice'
        with patch.object(race.subprocess, 'run', side_effect=runner):
            with self.assertRaisesRegex(ValueError, 'round-again: invalid measurement'):
                race.run(args)

        args = self.args([dict(QUERY, shortlist=[D])], fit_races=True, round=True, analyzer='host',
                         output=self.root/'other')
        with patch.object(race.subprocess, 'run', side_effect=self.fit_analyzer):
            with self.assertRaisesRegex(ValueError, 'leaves the native fit menu'):
                race.run(args)

    def test_front_of_an_earlier_race(self):
        times = {f'rmma.m1.n1.w{i}x1': 100. + i for i in range(1, 11)}
        # The fastest of another family, and no other of it.
        times.update({'r8.w4r1': 250., 'r8.w4r2': 251., 'staged': 400.})
        self.assertEqual(race_front.front(times), list(times)[:8] + ['r8.w4r1', 'staged'])
        archive = self.root/'races.jsonl.gz'
        with gzip.open(archive, 'wt', encoding='utf-8') as file:
            for board in (0x2782, 0x2684):
                print(json.dumps(dict(query=dict(QUERY, pci_id=board), times_us={A: 2., B: 1.})),
                      file=file)
        self.assertEqual(list(race_front.rows([archive], 0x2782)), [dict(QUERY, shortlist=[B, A])])
        with self.assertRaisesRegex(ValueError, 'raced twice'):
            list(race_front.rows([archive, archive], 0x2782))

    def test_fit_races_leave_out_a_call_another_authority_keeps(self):
        wide = dict(QUERY, format='nvfp4', policy='a16', tokens=20)

        def analyzer(reason):
            def run(cmd, **kw):
                rows = []
                for request in map(json.loads, kw['input'].splitlines()):
                    held = request['format'] == 'nvfp4'
                    rows.append(dict(launch='graph', fit_arch=89, fit_kernel_sha256=DIGEST,
                                     fit_candidates=[] if held else [A, B, C],
                                     relative_abstain=reason if held else 'none'))
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=''.join(json.dumps(row) + '\n' for row in rows))
            return run

        args = self.args([wide, QUERY], fit_races=True, analyzer='host', plan_only=True)
        with patch.object(race.subprocess, 'run', side_effect=analyzer('profile')):
            self.assertEqual(race.run(args), dict(cases=1, plan_only=True, without_menu=1))
        with (self.out/'shortlist.jsonl').open(encoding='utf-8') as file:
            frozen = [json.loads(line) for line in file]
        self.assertEqual([row['format'] for row in frozen], ['q4k'])
        # An empty menu for any other reason is a host that cannot plan the call.
        for rows, reason, error in (([wide, QUERY], 'format', 'nonempty list'),
                                    ([wide], 'profile', 'no call of the input has a fit menu')):
            args = self.args(rows, fit_races=True, analyzer='host', output=self.root/'other')
            with patch.object(race.subprocess, 'run', side_effect=analyzer(reason)):
                with self.assertRaisesRegex(ValueError, error):
                    race.run(args)

    def test_singleton_still_verified_via_serve(self):
        args = self.args([dict(QUERY, shortlist=[B])], serve=True)
        with patch.object(race.subprocess, 'run', side_effect=self.fake_tuner) as run:
            summary = race.run(args)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args.args[0][:2], ['lab', 'route-tune'])
        self.assertEqual(summary['confirmed'], 0)
        self.assertEqual(summary['verification_probes'], 1)
        self.assertFalse((self.out/'confirm.txt').exists())

    def test_invalid_analyzer_replies(self):
        args = self.args([QUERY], relative=True, analyzer='host', plan_only=True)
        for reply in ['', '{}', 'true', 'broken', '{"launch":"graph","shortlist":[]}',
                      json.dumps(dict(launch='stream', shortlist=[A])),
                      (json.dumps(dict(launch='graph', shortlist=[B]))+'\n')*2]:
            with self.subTest(reply=reply), patch.object(race.subprocess, 'run') as run:
                run.return_value.stdout = reply
                with self.assertRaises(ValueError):
                    race.run(args)
                self.assertFalse(self.out.exists())

    def test_reject_bad_evidence(self):
        changes = [lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                   lambda rows: rows[0].update(route='extra'), lambda rows: rows[0].update(run='screen'),
                   lambda rows: rows[0].update(device='other'), lambda rows: rows[0].update(calls=3),
                   lambda rows: rows[0].update(pci_device_id='0x2204'),
                   lambda rows: rows[0].update(protocol='copies'),
                   lambda rows: rows[0].update(median_us='nan')]
        for i, change in enumerate(changes):
            args = self.args([dict(QUERY, shortlist=[A,B,C])], output=self.root/str(i))
            def tuner(cmd, **kw):
                def mutate(phase, rows):
                    if phase == 'confirm':
                        change(rows)
                return self.fake_tuner(cmd, mutate, **kw)
            with self.subTest(i=i), patch.object(race.subprocess, 'run', side_effect=tuner):
                with self.assertRaises(ValueError):
                    race.run(args)
                self.assertFalse((args.output/'choices.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
