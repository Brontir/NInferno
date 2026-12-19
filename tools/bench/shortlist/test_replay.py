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
        gaps = result['projection_regret']
        self.assertEqual(gaps['ranked_or_evidence']['calls'], gaps['evidence']['calls'])
        self.assertEqual(gaps['ranked_or_evidence']['within_3pct'], 862)
        self.assertAlmostEqual(gaps['ranked_or_evidence']['summed_time_pct'], 1.7340345734)
        self.assertAlmostEqual(result['chosen_over_evidence'], 1.0106971922)
        self.assertEqual((result['chosen_answers_lost'], result['chosen_answers_gained']), (0, 0))

    def test_released_study_noise_floor(self):
        with gzip.open(ARCHIVE, 'rt', encoding='utf-8') as stream:
            result = replay.replay(json.loads(line, object_pairs_hook=qualify.unique_fields)
                                   for line in stream)
        floor = result['noise_floor']
        service = floor['service']
        # Evidence against Evidence is unbiased, and far below the selected service gain.
        self.assertEqual((service['profiles'], service['accepted_within_own_placebo']), (57, 1))
        self.assertAlmostEqual(service['geometric_mean'], 0.9998230880)
        self.assertAlmostEqual(service['median_abs_log_pct'], 0.0595697565)
        projection = floor['projection']
        self.assertEqual(projection['calls'], 1064)
        self.assertAlmostEqual(projection['evidence_repeat']['summed_time_pct'], 0.0908774428)
        # The table's remaining gap is what a split-half oracle is charged by noise alone.
        self.assertAlmostEqual(projection['oracle']['summed_time_pct'], 0.0083790732)
        self.assertAlmostEqual(result['projection_regret']['shortlist']['summed_time_pct'],
                               0.0094773359)

    def test_noise_floor_reads_no_route_and_changes_no_decision(self):
        before = replay.replay([self.data])
        for block in self.data['hold']:
            block['E']['seconds'] *= 2 if block is self.data['hold'][0] else 1
        after = replay.replay([self.data])
        self.assertEqual(after['accepted'], before['accepted'])
        self.assertAlmostEqual(after['noise_floor']['service']['geometric_mean'],
                               before['noise_floor']['service']['geometric_mean'] / 2 ** .5)
        self.assertEqual(after['noise_floor']['projection'], before['noise_floor']['projection'])

    def test_projection_noise_splits_the_held_passes(self):
        halves = [('stock', {'stock': (10., 11.), 'other': (9., 12.)}),
                  ('stock', {'stock': (20., 20.), 'other': (30., 30.)})]
        noise = replay.projection_noise(halves)
        self.assertAlmostEqual(noise['evidence_repeat']['summed_time_pct'], 100 * (30 / 31 - 1))
        # The first-half winner 'other' costs 12 against the second-half best 11.
        self.assertAlmostEqual(noise['oracle']['summed_time_pct'], 100 * (32 / 31 - 1))
        self.assertAlmostEqual(noise['oracle']['mean_pct'], 50 * (12 / 11 - 1))

    def test_service_placebo_cancels_linear_drift(self):
        hold = [dict(E=dict(tokens=8, seconds=s)) for s in (1.00, 1.03, 1.05, 1.08)]
        # Blocks EA, AE, AE, EA put Evidence at steps 0, 3, 5 and 7 of a steady drift.
        self.assertAlmostEqual(replay.service_placebo(dict(hold=hold)),
                               (1.03 / 1.00 * 1.05 / 1.08) ** .5)
        hold[2]['E']['tokens'] = 9
        with self.assertRaisesRegex(ValueError, 'held token counts differ'):
            replay.service_placebo(dict(hold=hold))

    def test_selected_service_cohort_sensitivity(self):
        with gzip.open(ARCHIVE, 'rt', encoding='utf-8') as stream:
            profiles = [json.loads(line, object_pairs_hook=qualify.unique_fields) for line in stream]
        for excluded, count, ratio in ((['A100 SXM4'], 54, 1.0085144782),
                                       (['A100 SXM4', 'RTX 3090'], 47, 1.0058641158)):
            with self.subTest(excluded=excluded):
                result = replay.replay(profiles, exclude_gpus=excluded)
                self.assertEqual(result['profiles'], 57)
                self.assertEqual(result['accepted'], 29)
                self.assertAlmostEqual(result['chosen_over_evidence'], 1.0106971922)
                subset = result['chosen_service_subset']
                self.assertEqual(subset['excluded_gpus'], excluded)
                self.assertEqual(subset['profiles'], count)
                self.assertAlmostEqual(subset['chosen_over_evidence'], ratio)

    def test_retrospective_margin_leaves_frozen_replay_unchanged(self):
        with gzip.open(ARCHIVE, 'rt', encoding='utf-8') as stream:
            profiles = [json.loads(line, object_pairs_hook=qualify.unique_fields) for line in stream]
        frozen = replay.replay(profiles, exclude_gpus=['A100 SXM4'])
        audited = replay.replay(profiles, exclude_gpus=['A100 SXM4'], audit_margin=True)
        margin = audited.pop('exploratory_margin_audit')
        self.assertEqual(audited, frozen)
        self.assertEqual(margin['calls'], 1064)
        self.assertEqual(margin['original']['changed_routes'], 479)
        self.assertEqual(margin['margin']['changed_routes'], 313)
        self.assertEqual(margin['original']['slower_than_evidence'], 11)
        self.assertEqual(margin['margin']['slower_than_evidence'], 0)
        self.assertAlmostEqual(margin['fraction_of_original_savings_retained'], 0.8286598005)
        self.assertAlmostEqual(margin['margin']['summed_gap_to_fastest_pct'], 0.3352847068)

    def test_margin_requires_both_passes_and_uses_the_full_comparison_radius(self):
        row = dict(evidence='stock', probes={'stock': [103, 102], 'winner': [100, 100]})
        self.assertEqual(replay.margin_route(row, 'winner'), 'stock')
        row['probes']['stock'] = [103, 103]
        self.assertEqual(replay.margin_route(row, 'winner'), 'winner')
        row['times'] = {**row['probes'], 'other_a': [100, 95], 'other_b': [100, 105]}
        self.assertEqual(replay.margin_route(row, 'winner'), 'stock')

    def test_unknown_or_empty_service_subset_fails(self):
        with self.assertRaisesRegex(ValueError, 'excluded GPU model not in archive'):
            replay.replay([self.data], exclude_gpus=['unknown'])
        with self.assertRaisesRegex(ValueError, 'no profiles after GPU exclusions'):
            replay.replay([self.data], exclude_gpus=[self.data['gpu']])

    def test_decision_replays_once(self):
        result = replay.replay([self.data])
        self.assertEqual(result['profiles'], 1)
        self.assertEqual(result['projection_regret']['shortlist']['calls'], len(self.data['cal']['rows']))
        with self.assertRaisesRegex(ValueError, 'repeated profile'):
            replay.replay([self.data, self.data])

    def test_held_time_cannot_choose_a_kernel(self):
        rows = self.data['cal']['rows']
        before = [replay.frozen_winner(row) for row in rows]
        margin_before = replay.replay([self.data], audit_margin=True)['exploratory_margin_audit']
        for timing in self.data['validation']:
            for passes in timing['prices'].values():
                passes[:] = [1.0] * 4
        result = replay.replay([self.data], audit_margin=True)
        self.assertEqual(result['projection_regret']['shortlist']['mean_pct'], 0)
        margin_after = result['exploratory_margin_audit']
        self.assertEqual(margin_before['margin']['changed_routes'],
                         margin_after['margin']['changed_routes'])
        self.assertIsNone(margin_after['fraction_of_original_savings_retained'])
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
