"""Offline tests of the shortlist service gate."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import qualify


TABLE = '1' * 64
PROJECTION = '2' * 64
IDENTITY = dict(model_sha256='3' * 64, server_sha256='4' * 64, width=4,
                device='GPU-00000000-0000-0000-0000-000000000001')


def observations():
    def arm(policy, task_keys):
        baseline = policy == 'evidence'
        return dict(policy=policy, identity=IDENTITY.copy(), table_sha256=None if baseline else TABLE,
                    tokens=768, seconds=101.0 if baseline else 100.0,
                    answers=dict(zip(task_keys, (True, True, False), strict=True)),
                    routes={PROJECTION: 'r8.w4r1' if baseline else 'ggml_vec'})

    def pair(order, task_keys):
        return [arm(policy, task_keys) for policy in order]

    evidence_first = ('evidence', 'shortlist')
    shortlist_first = evidence_first[::-1]
    screen_tasks = [ch * 64 for ch in 'abc']
    confirm_tasks = [ch * 64 for ch in 'def']
    return dict(schema='ninferno-shortlist-qualification/1', table_sha256=TABLE,
                screen=[pair(evidence_first, screen_tasks), pair(shortlist_first, screen_tasks)],
                confirm=[pair(shortlist_first, confirm_tasks), pair(evidence_first, confirm_tasks)])


class Qualification(unittest.TestCase):
    def test_paired_improvement_and_exact_threshold(self):
        data = observations()
        for pair in data['confirm']:
            for arm in pair:
                if arm['policy'] == 'evidence':
                    arm['seconds'] = 100.5
        result = qualify.qualify(data, minimum_correct=2)
        self.assertEqual(result['policy'], 'shortlist')
        self.assertEqual(result['identity'], IDENTITY)
        self.assertEqual(result['table_sha256'], TABLE)
        self.assertEqual(result['reasons'], [])
        self.assertAlmostEqual(result['phases']['confirm']['geometric_mean'], 1.005)

    def test_a_qa_gain_cannot_replace_a_lost_task(self):
        data = observations()
        selected = data['screen'][0][1]
        selected['answers'].update({'a' * 64: False, 'c' * 64: True})
        result = qualify.qualify(data, minimum_correct=2)
        self.assertEqual(result['policy'], 'evidence')
        self.assertEqual(result['phases']['screen']['pairs'][0]['lost_answers'], 1)

    def test_explicit_minimum_baseline_answers_applies_to_every_pair(self):
        data = observations()
        data['confirm'][1][0]['answers']['d' * 64] = False
        result = qualify.qualify(data, minimum_correct=2)
        self.assertEqual(result['policy'], 'evidence')
        self.assertTrue(any('insufficient correct baseline' in reason for reason in result['reasons']))
        self.assertEqual(qualify.qualify(data, minimum_correct=1)['policy'], 'shortlist')
        for invalid in (0, -1, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                qualify.qualify(data, minimum_correct=invalid)

    def test_accepted_table_without_matched_route_change_fails(self):
        for routes in ({}, {'9' * 64: 'ggml_vec'}, {PROJECTION: 'r8.w4r1'}):
            with self.subTest(routes=routes):
                data = observations()
                data['screen'][0][1]['routes'] = routes
                result = qualify.qualify(data, minimum_correct=2)
                self.assertEqual(result['policy'], 'evidence')
                self.assertEqual(result['phases']['screen']['pairs'][0]['changed_routes'], 0)

    def test_both_pairs_and_both_phases_must_improve(self):
        for evidence_seconds in ((100.0, 130.0), (100.1, 100.2)):
            with self.subTest(evidence_seconds=evidence_seconds):
                data = observations()
                data['confirm'][0][1]['seconds'], data['confirm'][1][0]['seconds'] = evidence_seconds
                result = qualify.qualify(data, minimum_correct=2)
                self.assertEqual(result['policy'], 'evidence')

    def test_rejects_mismatched_comparisons(self):
        samples = (
            ('identity', dict(IDENTITY, device='GPU-00000000-0000-0000-0000-000000000002')),
            ('identity', dict(IDENTITY, width=1)),
            ('identity', dict(IDENTITY, model_sha256='0' * 64)),
            ('identity', dict(IDENTITY, server_sha256='0' * 64)),
            ('table_sha256', '0' * 64),
            ('policy', 'evidence'),
            ('tokens', 769),
            ('seconds', float('nan')),
            ('seconds', float('inf')),
            ('seconds', 0),
            ('answers', {'9' * 64: True}),
            ('routes', {PROJECTION: 'none'}),
        )
        for field, value in samples:
            with self.subTest(field=field, value=value):
                data = observations()
                data['screen'][0][1][field] = value
                with self.assertRaises(ValueError):
                    qualify.qualify(data, minimum_correct=2)

    def test_rejects_reused_tasks_and_wrong_order(self):
        data = observations()
        data['confirm'] = deepcopy(data['screen'][::-1])
        with self.assertRaisesRegex(ValueError, 'reused'):
            qualify.qualify(data, minimum_correct=2)
        data = observations()
        data['confirm'][0].reverse()
        with self.assertRaisesRegex(ValueError, 'order'):
            qualify.qualify(data, minimum_correct=2)

    def test_cli_writes_decision_only_for_valid_input(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'observations.json'
            path.write_text(json.dumps(observations()), encoding='utf-8')
            output = StringIO()
            with redirect_stdout(output):
                qualify.main([str(path), '--minimum-correct', '2'])
            self.assertEqual(json.loads(output.getvalue())['policy'], 'shortlist')
            path.write_text('{"screen":null,"screen":null}', encoding='utf-8')
            output, errors = StringIO(), StringIO()
            with redirect_stdout(output), redirect_stderr(errors), self.assertRaises(SystemExit) as exc:
                qualify.main([str(path), '--minimum-correct', '2'])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn('duplicate JSON field', errors.getvalue())
            self.assertEqual(output.getvalue(), '')


if __name__ == '__main__':
    unittest.main()
