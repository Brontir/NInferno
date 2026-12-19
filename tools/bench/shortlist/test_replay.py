"""Replay the released archive and exercise invalid records on one profile."""
import gzip
import json
from pathlib import Path
import unittest

import qualify
import replay


ARCHIVE = Path(__file__).resolve().parents[1] / 'data/relative/field.jsonl.gz'


class ReplayTests(unittest.TestCase):
    def setUp(self):
        with gzip.open(ARCHIVE, 'rt', encoding='utf-8') as stream:
            self.data = json.loads(next(stream))

    def test_released_study(self):
        with gzip.open(ARCHIVE, 'rt', encoding='utf-8') as stream:
            result = replay.replay(json.loads(line, object_pairs_hook=qualify.unique_fields)
                                   for line in stream)
        self.assertEqual((result['profiles'], result['boards'], result['accepted']), (57, 22, 29))
        self.assertEqual(result['projection_regret']['shortlist']['within_3pct'], 1064)
        self.assertEqual(result['projection_regret']['chosen']['within_3pct'], 976)
        self.assertAlmostEqual(result['chosen_over_evidence'], 1.0106971922)
        self.assertEqual((result['chosen_answers_lost'], result['chosen_answers_gained']), (0, 0))

    def test_decision_replays_once(self):
        result = replay.replay([self.data])
        self.assertEqual(result['profiles'], 1)
        self.assertEqual(result['projection_regret']['shortlist']['calls'], len(self.data['cal']['rows']))
        with self.assertRaisesRegex(ValueError, 'repeated profile'):
            replay.replay([self.data, self.data])

    def test_held_time_cannot_choose_a_kernel(self):
        rows = self.data['cal']['rows']
        before = [replay.frozen_winner(row) for row in rows]
        for timing in self.data['validation']:
            for passes in timing['prices'].values():
                passes[:] = [1.0] * 4
        stats = replay.replay([self.data])['projection_regret']
        self.assertEqual(stats['shortlist']['mean_pct'], 0)
        self.assertEqual(before, [replay.frozen_winner(row) for row in rows])

    def test_unrelated_or_wrong_launch_cannot_qualify(self):
        for arm in self.data['obs']['screen'][0]:
            routes = arm['routes']
            for key in ('0' * 64, next(iter(routes))):
                with self.subTest(policy=arm['policy'], key=key):
                    arm['routes'] = {**routes, key: 'wrong_schedule'}
                    with self.assertRaisesRegex(ValueError, 'observed route'):
                        replay.replay([self.data])
                    arm['routes'] = routes

    def test_same_total_cannot_hide_changed_request_budgets(self):
        for block in self.data['hold']:
            for arm in block.values():
                for request, budget in zip(arm['workload']['timed'][:2], (79, 81)):
                    request['max_tokens'] = request['completion_tokens'] = budget
        with self.assertRaisesRegex(ValueError, 'request budget'):
            replay.replay([self.data])

    def test_model_binding(self):
        self.data['files'][0]['sha256'] = '8' * 64
        with self.assertRaisesRegex(ValueError, 'source weights differ'):
            replay.replay([self.data])

    def test_ratio_of_sums_differs_from_average_regret(self):
        stats = replay.regret([(2., 1.), (9., 9.)])
        self.assertAlmostEqual(stats['mean_pct'], 50)
        self.assertAlmostEqual(stats['summed_time_pct'], 10)

    def test_requires_full_held_sweep(self):
        prices = self.data['validation'][0]['prices']
        prices.pop(next(iter(prices)))
        with self.assertRaisesRegex(ValueError, 'incomplete timing menu'):
            replay.replay([self.data])

    def test_counterfeit_calibration_and_held_identity_fail(self):
        arm = self.data['hold'][0]['A']
        arm['identity']['model_sha256'] = '8' * 64
        with self.assertRaisesRegex(ValueError, 'held workload or identity'):
            replay.replay([self.data])
        self.data['cal']['rows'][0]['winner'] = 'unmeasured'
        with self.assertRaisesRegex(ValueError, 'table digest'):
            replay.replay([self.data])


if __name__ == '__main__':
    unittest.main()
