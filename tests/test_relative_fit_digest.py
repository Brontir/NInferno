#!/usr/bin/env python3
"""Verify that the offline fit and CMake bind the same kernel and host inputs."""

import argparse
import collections
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/bench"))
from relative_fit_digest import (OWN, RULES, board_lines, duel_digest, duel_inputs, fit_menu,
                                 fit_scope, input_digest, input_requests, input_sample,
                                 kernel_digest, limit_lines, measurement_identity, race_limits,
                                 ring_digest, scope_lines, selected_inputs, within)

import relative_board
import relative_census
import relative_replay
from relative_fit_folds import (SHAPE_FOLDS, as_in_a_round, band, carried_bands, carry_votes,
                                fold_of, margin_lead, margin_pair, model_fold, race_weight,
                                regret_table, served_pick, time_weight)
try:  # the fitter needs NumPy and LightGBM, which a build host may lack
    import numpy as np
    import fit_relative_selector as fitter
except ImportError:
    fitter = None

MODULE = ROOT / "src/ops/generic/relative_fit_digest.cmake"
GENERIC = "src/ops/generic"
CMAKE = None


class RelativeFitFoldsTest(unittest.TestCase):
    def test_a_shape_leaves_the_fit_whole_and_a_board_is_its_own_fold(self):
        q = {"pci_id": 8708, "format": "q4k", "epilogue": "store", "n": 5120, "k": 5120, "tokens": 1}
        wide = dict(q, tokens=48, pci_id=9860)
        self.assertEqual(fold_of(q, "shape"), fold_of(wide, "shape"))
        self.assertIn(fold_of(q, "shape"), range(SHAPE_FOLDS))
        self.assertEqual((fold_of(q, "board"), fold_of(wide, "board")), (8708, 9860))
        self.assertEqual([band(t) for t in (1, 4, 5, 16, 17, 32, 33, 128)],
                         ["1-4", "1-4", "5-8", "9-16", "17-32", "17-32", "33+", "33+"])

    def test_regret_sums_time_and_counts_evidence_only_where_it_was_raced(self):
        table = regret_table([(86, 2, 100.0, 100.0, 110.0), (86, 2, 300.0, 330.0, None),
                              (89, 40, 50.0, 50.0, 50.0)])
        rows = {(arch, name): rest for arch, name, *rest in table}
        races, relative, evidence, raced = rows[(86, "1-4")]
        self.assertEqual((races, raced), (2, 1))
        self.assertAlmostEqual(relative, 7.5)
        self.assertAlmostEqual(evidence, 10.0)
        self.assertEqual(rows[(89, "33+")], [1, 0.0, 0.0, 1])
        self.assertEqual(rows[("all", "all")][0], 3)
        self.assertEqual([key for key in rows if key[0] == 86], [(86, "1-4"), (86, "all")])


class RelativeFitModelFoldTest(unittest.TestCase):
    def test_a_held_out_model_takes_every_race_of_its_geometries_out_of_the_fit(self):
        shapes = {("q4k", "a8", "store", 5120, 5120), ("q6k", "a8", "add", 5120, 17408)}
        own = {"pci_id": 8708, "format": "q4k", "n": 5120, "k": 5120, "tokens": 6}
        self.assertEqual(model_fold(own, shapes), "test")
        self.assertEqual(model_fold(dict(own, pci_id=9860, tokens=48), shapes), "test")
        # Another quantization or epilogue of the same projection teaches the same model.
        self.assertEqual(model_fold(dict(own, format="iq4xs"), shapes), "out")
        self.assertEqual(model_fold(dict(own, epilogue="add"), shapes), "out")
        self.assertEqual(model_fold(dict(own, k=17408, format="q5k", epilogue="add"), shapes),
                         "out")
        self.assertEqual(model_fold(dict(own, n=17408), shapes), "fit")
        self.assertEqual(model_fold(dict(own, k=6144), shapes), "fit")

    def test_a_table_keys_by_a_model_or_a_board_as_by_an_architecture(self):
        table = regret_table([("gemma", 2, 100.0, 104.0, 110.0), ("0x2206", 2, 100.0, 100.0, None)])
        rows = {(key, name): rest for key, name, *rest in table}
        self.assertAlmostEqual(rows[("gemma", "all")][1], 4.0)
        self.assertEqual(rows[("0x2206", "all")], [1, 0.0, None, 0])
        self.assertAlmostEqual(rows[("all", "all")][1], 2.0)


@unittest.skipUnless(fitter, "NumPy and LightGBM are not installed")
class RelativeFitValidationTest(unittest.TestCase):
    """The scores of --validate model and --test, with a stub for the trees and the hosts."""

    class FirstInput:  # a "fit" that scores a candidate by its first input, higher first
        def predict(self, x):
            return x[:, 0]

    def setUp(self):
        self.fits = []
        saved = fitter.train, fitter.evidence_choice, fitter.project
        fitter.train = lambda x, y, sizes, weights: (self.fits.append(len(sizes)),
                                                     self.FirstInput())[1]
        fitter.evidence_choice = lambda hosts, races: ["b"] * len(races)
        for name, value in zip(("train", "evidence_choice", "project"), saved):
            self.addCleanup(setattr, fitter, name, value)

    @staticmethod
    def race(times, **query):
        query = dict({"pci_id": 8708, "format": "q4k", "policy": "a8", "epilogue": "store",
                      "tokens": 2}, **query)
        return fitter.Race(86, query, ["a", "b"], np.asarray(times, dtype=np.float64),
                           ["rmma", "ggml_vec"], ("ga102", 82))

    def test_a_model_is_scored_by_a_fit_without_its_geometries(self):
        races = [self.race([10.0, 20.0], n=64, k=64),                  # the model's own
                 self.race([30.0, 20.0], n=64, k=64, format="q6k"),     # its geometry: out
                 self.race([5.0, 6.0], n=32, k=64), self.race([7.0, 6.0], n=32, k=32)]
        x = np.asarray([[3, 0], [0, 0]] * 4, dtype=np.float32)          # the stub leads "a" by 3
        y, weights = np.zeros(8), np.ones(4)
        scored = fitter.held_out_models(x, y, races, weights, {},
                                        {"m": {("q4k", "a8", "store", 64, 64): 12}})
        self.assertEqual(self.fits, [2])
        self.assertEqual(list(scored), ["m"])
        (race, scores, walk), = scored["m"]
        self.assertIs(race, races[0])
        self.assertEqual((list(scores), walk), ([3.0, 0.0], 1))
        # The served pick: the first candidate past the margin, the walk's route under it.
        rows = {(key, name): rest for key, name, *rest in fitter.validate(scored["m"], 1.0, ["m"])}
        self.assertAlmostEqual(rows[("m", "all")][1], 0.0)
        self.assertAlmostEqual(rows[("m", "all")][2], 100.0)
        rows = {(key, name): rest for key, name, *rest in fitter.validate(scored["m"], 5.0, ["m"])}
        self.assertAlmostEqual(rows[("m", "all")][1], 100.0)
        # A round's calls weigh a race's time: twelve layers against one of another model.
        other = (self.race([10.0, 10.0], n=8, k=8), np.asarray([3.0, 0.0]), 1)
        rows = {(key, name): rest for key, name, *rest in fitter.validate(
            scored["m"] + [other], 5.0, ["all models"] * 2, [12, 1])}
        self.assertAlmostEqual(rows[("all models", "all")][1], 100 * (250.0 / 130.0 - 1))
        # A call no round makes is no race of the table.
        rows = fitter.validate(scored["m"] + [other], 5.0, ["m", "n"], [12, 0])
        self.assertEqual(rows, fitter.validate(scored["m"], 5.0, ["m"]))
        with self.assertRaisesRegex(ValueError, "names the models"):
            fitter.held_out_models(x, y, races, weights, {}, {})
        with self.assertRaisesRegex(ValueError, "no races to fit or to test for m"):
            fitter.held_out_models(x, y, races, weights, {},
                                   {"m": {("q8", "a8", "store", 64, 64): 1}})

    def test_only_boards_the_fit_has_not_seen_are_tested(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "held.jsonl.gz"
            rows = [{"arch": 86, "query": {"pci_id": pci, "format": "q4k", "n": 64, "k": 64,
                                           "tokens": 2},
                     "times_us": {"a": [10.0, 30.0, 20.0], "b": [10.0, 10.0, 10.0]}}
                    for pci in (0x2204, 0x2206)]
            with gzip.open(path, "wt", encoding="utf-8") as file:
                file.writelines(json.dumps(row) + "\n" for row in rows)
            seen = [self.race([1.0, 2.0], n=64, k=64)]
            unseen = fitter.unseen_boards(path, seen)
            self.assertEqual([row["query"]["pci_id"] for row in unseen], [0x2206])
            self.assertEqual(unseen[0]["times_us"], {"a": 20.0, "b": 10.0})
            with self.assertRaisesRegex(ValueError, "no board the fit has not seen"):
                fitter.unseen_boards(path, seen + [self.race([1.0, 2.0], n=64, k=64,
                                                             pci_id=0x2206)])
            calls = []

            def project(host, part, digest, exporters, kept, complete=True):
                calls.append(complete)
                for row in part:
                    yield (row, ["a", "b"], [[3.0, 0.0], [0.0, 0.0]],
                           [row["times_us"]["a"], row["times_us"]["b"]], ["rmma", "ggml_vec"],
                           ("ga102", 82))
            fitter.project = project
            scored = fitter.test_boards(self.FirstInput(), unseen, {86: "host"}, "d" * 64)
            self.assertEqual(calls, [False])   # an older archive's menu may be incomplete
            (race, scores, walk), = scored
            self.assertEqual((race.query["pci_id"], list(scores), walk), (0x2206, [3.0, 0.0], 1))
            self.assertEqual(list(race.times), [20.0, 10.0])


class RelativeFitMarginTest(unittest.TestCase):
    def test_the_margin_is_the_lead_where_the_typical_loss_reaches_the_percentage(self):
        # A lead of g costs g percent of time here, so 5 % is a lead of about 5.
        pairs = [(lead / 100, lead / 10000) for lead in range(1, 2001)]
        self.assertAlmostEqual(margin_lead(pairs, 5), 5.0, delta=2.6)
        self.assertLess(margin_lead(pairs, 5), margin_lead(pairs, 10))
        self.assertEqual(margin_lead(pairs[::-1], 5), margin_lead(pairs, 5))
        with self.assertRaisesRegex(ValueError, "no score lead"):
            margin_lead(pairs, 50)

    def test_only_a_change_of_kernel_family_makes_a_margin_pair(self):
        scores, times = [2.0, 3.5, 1.0], [11.0, 10.0, 12.0]
        # The first candidate (index 1) against a walk's route of another family.
        self.assertEqual(margin_pair(scores, times, [0, 1, 0], 0), (1.5, 11.0 / 10.0 - 1))
        # The race contradicts the order: the pair says so with a negative slowdown.
        self.assertLess(margin_pair(scores, [9.0, 10.0, 12.0], [0, 1, 0], 0)[1], 0)
        # A schedule of the first's own family, the first itself, an untimed walk's route.
        self.assertIsNone(margin_pair(scores, times, [0, 1, 1], 2))
        self.assertIsNone(margin_pair(scores, times, [0, 1, 0], 1))
        self.assertIsNone(margin_pair(scores, times, [0, 1, 0], None))

    def test_the_served_pick_holds_the_walk_only_on_a_narrow_change_of_family(self):
        scores, families = [2.0, 3.5, 1.0], ["rmma", "ggml_vec", "rmma"]
        # The walk's route (index 0) is another family, 1.5 behind the first.
        self.assertEqual(served_pick(scores, families, 0, 1.6), 0)
        self.assertEqual(served_pick(scores, families, 0, 1.5), 1)
        self.assertEqual(served_pick(scores, families, 0, 0), 1)
        # A schedule of the first's family yields at any lead, as does a walk not raced.
        self.assertEqual(served_pick(scores, ["rmma", "rmma", "r8"], 0, 99), 1)
        self.assertEqual(served_pick(scores, families, None, 99), 1)
        self.assertEqual(served_pick(scores, families, 1, 99), 1)


class RelativeRaceWeightTest(unittest.TestCase):
    def test_a_served_shape_counts_twice_and_once_more_a_doubling_of_its_layers(self):
        self.assertEqual([race_weight(layers) for layers in (0, 1, 2, 64)], [1, 2, 3, 8])
        self.assertLess(race_weight(48), race_weight(52))

    def test_a_race_weighs_by_the_root_of_its_time_within_bounds(self):
        self.assertEqual([time_weight(us) for us in (1, 12.5, 50, 200, 3200, 1e6)],
                         [.5, .5, 1, 2, 8, 8])


class RelativeFitRoundsTest(unittest.TestCase):
    race = dict(arch=86, query=dict(format="q4k", tokens=4), fit_kernel_sha256="d" * 64,
                times_us={"rmma.a": 10.0, "rmma.b": 12.0, "rmma.c": 30.0, "r8.a": 11.0,
                          "r8.b": 14.0, "tiled.a": 40.0, "ggml_mmq": 9.0},
                unstable=["ggml_mmq", "r8.b"])

    def test_a_route_timed_as_in_a_round_takes_that_time_and_its_family_moves_with_it(self):
        timed = dict(self.race, protocol="round", unstable=[], times_us={
            "rmma.a": 11.0, "rmma.b": 15.0, "r8.a": 15.0, "ggml_mmq": 16.0})
        row = as_in_a_round(self.race, timed)
        self.assertEqual(row["times_us"], {
            "rmma.a": 11.0, "rmma.b": 15.0, "rmma.c": 32.0,  # its family moved by 1 and 3
            "r8.a": 15.0, "r8.b": 18.0,                      # by 4
            "tiled.a": 43.0,                                 # no route of its own: the median
            "ggml_mmq": 16.0})
        self.assertEqual(row["unstable"], ["r8.b"])  # what disagreed and was not timed again
        self.assertEqual(self.race["times_us"]["rmma.c"], 30.0)  # the archive's row is kept

    def test_a_route_unstable_as_in_a_round_keeps_the_race_s_time_moved(self):
        timed = dict(self.race, protocol="round", unstable=["rmma.b", "ggml_mmq"], times_us={
            "rmma.a": 12.0, "rmma.b": 99.0, "ggml_mmq": 1.0})
        row = as_in_a_round(self.race, timed)
        self.assertEqual(row["times_us"]["rmma.b"], 14.0)
        self.assertEqual(row["unstable"], ["ggml_mmq", "r8.b"])  # in both: out of the fit

    def test_a_move_never_takes_a_time_to_nothing(self):
        timed = dict(self.race, protocol="round", times_us={"rmma.c": 10.0})
        self.assertEqual(as_in_a_round(self.race, timed)["times_us"]["rmma.a"], 5.0)

    @unittest.skipIf(fitter is None, "needs NumPy and LightGBM")
    def test_a_round_s_times_replace_a_race_of_the_same_kernels_or_are_one_of_their_own(self):
        with tempfile.TemporaryDirectory() as directory:
            def archive(name, *rows):
                path = Path(directory) / name
                with gzip.open(path, "wt", encoding="utf-8") as file:
                    file.writelines(json.dumps(row) + "\n" for row in rows)
                return path
            races = [archive("races.gz", self.race)]
            timed = dict(self.race, protocol="round", unstable=[], times_us={"rmma.a": 11.0})

            def rows(*rounds):
                found = fitter.round_rows([archive("rounds.gz", *rounds)])
                return [row for batch in fitter.batches(races, {}, found) for row in batch]
            self.assertEqual(rows(timed)[0]["times_us"]["rmma.c"], 31.0)
            alone = dict(timed, query=dict(format="q4k", tokens=5))
            self.assertEqual([(row["query"]["tokens"], len(row["times_us"]), row["identity"])
                              for row in rows(alone)], [(4, 7, "d" * 64), (5, 1, "d" * 64)])
            for bad, message in ((dict(timed, protocol="graph"), "otherwise than as in a round"),
                                 (dict(timed, fit_kernel_sha256="e" * 64), "other kernels")):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    rows(bad)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                rows(timed, timed)
            # Races of earlier kernels fill in the calls the fit's own do not hold, with their
            # own round times, and never bring an architecture of their own.
            old = [archive("earlier.gz", dict(self.race, fit_kernel_sha256="e" * 64),
                           dict(self.race, fit_kernel_sha256="e" * 64,
                                query=dict(format="q4k", tokens=6)))]
            times = fitter.round_rows([archive("earlier-rounds.gz", dict(
                timed, fit_kernel_sha256="e" * 64, query=dict(format="q4k", tokens=6)))])
            held = {json.dumps(self.race["query"], sort_keys=True)}
            filled = [row for batch in fitter.earlier_batches(old, times, held, {self.race["arch"]})
                      for row in batch]
            self.assertEqual([(row["query"]["tokens"], row["times_us"]["rmma.c"]) for row in filled],
                             [(6, 31.0)])
            with self.assertRaisesRegex(ValueError, "--races none of it"):
                list(fitter.earlier_batches(old, times, held, {120}))
            # An explicit predecessor is diagnostic even at zero. Refuse it on either input
            # before merging or deduplicating the same query.
            for count in (0, 4096):
                diagnostic = dict(timed, round_before_bytes=count)
                for prefix in ((), (timed,)):
                    with self.subTest(count=count, duplicate=bool(prefix)):
                        with self.assertRaisesRegex(ValueError, "round_before_bytes"):
                            rows(*prefix, diagnostic)
                        source = archive("diagnostic.gz", *prefix, diagnostic)
                        with self.assertRaisesRegex(ValueError, "round_before_bytes"):
                            list(fitter.batches([source], {}))


class RelativeFitCarryTest(unittest.TestCase):
    @staticmethod
    def picks(arch, board, tokens, races, relative, evidence, untimed=0, shape="s", best=100.0):
        # `races` races of a shape whose pick and evidence route lose these percents of the
        # best time, and `untimed` more whose evidence route was not raced.
        return ([(arch, board, tokens, shape, best, best * (1 + relative / 100),
                  best * (1 + evidence / 100))] * races +
                [(arch, board, tokens, shape, best, 5 * best, None)] * untimed)

    def test_a_vote_sums_one_boards_band_over_the_races_that_timed_evidence(self):
        votes = carry_votes(self.picks(86, "a", 12, 150, 2.0, 5.0, untimed=40) +
                            self.picks(86, "a", 64, 100, 1.0, 1.0) +
                            self.picks(86, "b", 16, 120, 4.0, 3.0))
        self.assertEqual([vote[:5] for vote in votes],
                         [(86, "a", 9, 16, 150), (86, "b", 9, 16, 120), (86, "a", 33, None, 100)])
        # The races without an evidence time enter neither regret.
        self.assertEqual([tuple(round(v, 6) for v in vote[5:7]) for vote in votes],
                         [(2.0, 5.0), (4.0, 3.0), (1.0, 1.0)])

    def test_a_vote_is_as_sure_as_its_shapes_agree_not_as_many_races_as_it_has(self):
        def error(*shapes):
            return carry_votes([pick for name, (gap, best, races) in enumerate(shapes)
                                for pick in self.picks(86, "a", 12, races, 5.0 + gap, 5.0,
                                                       shape=name, best=best)])[0][7]
        # One shape says nothing of the next one, however many widths of it were raced.
        self.assertEqual(error((-2.0, 100.0, 300)), float("inf"))
        # Shapes that agree leave no error, and more races of the same shapes take none away.
        self.assertAlmostEqual(error((-2.0, 100.0, 5), (-2.0, 100.0, 5)), 0)
        apart = error((-4.0, 100.0, 5), (0.0, 100.0, 5))
        self.assertAlmostEqual(apart, 4.0)
        self.assertAlmostEqual(error((-4.0, 100.0, 50), (0.0, 100.0, 50)), apart)
        # A shape that holds the band's time sets its error: the short ones hardly count.
        many = [(-4.0, 100.0, 5), (0.0, 100.0, 5)] * 20
        self.assertLess(error(*many), 1)
        self.assertGreater(error((-9.0, 9000.0, 5), *many), 3)

    def test_a_band_is_carried_where_every_held_out_board_beats_evidence_past_the_noise(self):
        votes = [(86, "a", 1, 4, 300, 1.0, 3.0), (86, "b", 1, 4, 300, 2.0, 2.5),
                 # One board of two is worse than the evidence walk: the band is refused.
                 (86, "a", 5, 8, 300, 1.0, 3.0), (86, "b", 5, 8, 300, 4.0, 3.5),
                 # Better, by less than the noise of two regrets.
                 (86, "a", 9, 16, 300, 1.29, 1.33), (86, "b", 9, 16, 300, 1.0, 3.0),
                 # A board of too few races does not testify, for or against.
                 (86, "a", 17, 32, 300, 1.0, 3.0), (86, "b", 17, 32, 20, 9.0, 1.0),
                 (86, "a", 33, None, 20, 1.0, 3.0), (86, "b", 33, None, 20, 1.0, 3.0),
                 # An architecture of one board was examined with none of its own in the fit.
                 (75, "t", 1, 4, 300, 1.0, 3.0)]
        self.assertEqual(carried_bands(votes), [(86, 1, 4), (86, 17, 32)])
        self.assertEqual(carried_bands(votes, floor=10), [(86, 1, 4), (86, 33, None)])
        self.assertEqual(carried_bands(votes, noise=0),
                         [(86, 1, 4), (86, 9, 16), (86, 17, 32)])
        self.assertEqual(carried_bands([]), [])

    def test_the_board_tables_name_each_raced_board_and_each_carried_band(self):
        big = (128.0, 1008.0, 2.52, 562500.0, 0.0, 0.0)
        small = (60.0, 504.0, 2.61, 800000.0, 0.0, 0.0)
        lines = board_lines({(89, small): "ad104:60", (89, big): "ad102:128",
                             (75, (68.0, 616.0, 1.545, 87000.5, 0.0, 0.0)): "tu102:68"},
                            [(89, 1, 4), (89, 33, None)])
        self.assertIn("    {75, {68.0f, 616.0f, 1.545f, 87000.5f, 0.0f, 0.0f}}, // tu102:68",
                      lines)
        self.assertLess(lines.index("    {89, {60.0f, 504.0f, 2.61f, 800000.0f, 0.0f, 0.0f}}, "
                                    "// ad104:60"),
                        lines.index("    {89, {128.0f, 1008.0f, 2.52f, 562500.0f, 0.0f, 0.0f}}, "
                                    "// ad102:128"))
        self.assertIn("constexpr std::array<FitCarry, 2> kFitCarried = {{", lines)
        self.assertEqual(lines[-3:], ["    {89, 1, 4},", "    {89, 33, 0},", "}};"])
        # A fit that carries nothing still compiles: an empty array, not an empty brace list.
        self.assertEqual(board_lines({(75, small): "tu102:68"}, [])[-2:],
                         ["constexpr std::array<FitCarry, 0> kFitCarried = {{", "}};"])
        with self.assertRaisesRegex(ValueError, "holds no board"):
            board_lines({}, [])


class RelativeBoardTest(unittest.TestCase):
    @staticmethod
    def row(tokens, device="ad102:128sm GPU-0a1b2c3d", **more):
        return dict({"arch": 89, "device": device, "fit_kernel_sha256": "k" * 64,
                     "query": {"pci_id": 0x2684, "format": "q4k", "n": 64, "k": 64,
                               "tokens": tokens},
                     "times_us": {"a": 1.0, "b": 2.0}}, **more)

    def test_an_archive_names_its_board_and_keeps_no_gpu_identity(self):
        rows = [self.row(4), self.row(1)]
        name, data = relative_board.pack(rows)
        self.assertEqual(name, "89-ad102-2684.jsonl.gz")
        packed = [json.loads(line) for line in gzip.decompress(data).decode().splitlines()]
        self.assertEqual([row["query"]["tokens"] for row in packed], [1, 4])
        self.assertEqual({row["device"] for row in packed}, {"ad102:128sm"})
        self.assertNotIn(b"GPU-", gzip.decompress(data))
        self.assertEqual(relative_board.pack(rows[::-1]), (name, data))
        self.assertEqual(relative_board.pack(packed), (name, data))

    def test_rows_of_two_boards_or_builds_or_a_repeated_query_are_refused(self):
        for bad, what in ((self.row(1), "raced twice"),
                          (self.row(2, device="ad103:80sm GPU-1"), "several GPUs"),
                          (self.row(2, device="ad102:128sm GPU-1"), "several GPUs"),
                          (self.row(2, fit_kernel_sha256="j" * 64), "several kernel builds"),
                          (self.row(2, arch=86), "several architectures")):
            with self.assertRaisesRegex(ValueError, what):
                relative_board.pack([self.row(1), bad])
        other = self.row(2)
        other["query"]["pci_id"] = 0x2704
        with self.assertRaisesRegex(ValueError, "several PCI device ids"):
            relative_board.pack([self.row(1), other])
        with self.assertRaisesRegex(ValueError, "no races"):
            relative_board.pack([])

    @unittest.skipUnless(os.name == "posix", "the stand-ins are scripts with a shebang")
    def test_an_interrupted_board_goes_on_and_ends_in_its_archive(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        head = f"#!{sys.executable}\nimport csv, json, os, sys\n"
        # The host: a menu of three routes, none for a wide NVFP4 call, one known board.
        host = """
for line in sys.stdin:
    q = json.loads(line)
    if q["pci_id"] == 0x9999:
        print(json.dumps({"error": "no facts"}))
        sys.exit(2)
    kept = q["format"] == "nvfp4" and q["tokens"] > 16
    print(json.dumps({"launch": "graph", "fit_arch": int(os.environ["ARCH"]), "chip": "ad102",
                      "fit_kernel_sha256": os.environ["DIGEST"], "relative_fit": "active",
                      "relative_fit_raced": os.environ["DIGEST"][0] == "a",
                      "relative_abstain": "device" if q["pci_id"] == 0x2204 else
                                          "profile" if kept else "none",
                      "fit_candidates": [] if kept else
                          ["rmma.m1.n1.w1x4", "rmma.m1.n1.w1x8", "rmma.m1.n1.w2x2"]}))
"""
        # The tuner: made-up times, one line in `log` a pass, a failure where DIE names a chunk.
        tuner = """
option = lambda name: sys.argv[sys.argv.index(name) + 1]
plan, out = option("--measure-only"), option("--routes-out")
with open(os.environ["LOG"], "a") as log:
    print(plan, file=log)
if os.environ.get("DIE") and os.environ["DIE"] in plan:
    sys.exit("the GPU fell off the bus")
head = ("format compute epilogue n k T route median_us run device protocol calls samples "
        "pci_device_id fit_arch fit_kernel_sha256").split()
with open(out, "w", newline="") as file:
    rows = csv.writer(file)
    rows.writerow(head)
    for line in open(plan):
        call = line.split()
        rows.writerow(call + [10 + int(call[-1][-1]), out, "ad102:128sm GPU-1", "graph", 2,
                              option("--samples"), "0x2684", os.environ["ARCH"],
                              os.environ["DIGEST"]])
"""
        for name, text in (("host", host), ("tuner", tuner)):
            (root / name).write_text(head + text)
            (root / name).chmod(0o755)
        shape = {"policy": "a16", "epilogue": "store", "n": 64, "k": 64, "models": {"m": 1}}
        (root / "census.jsonl").write_text("".join(
            json.dumps(dict(shape, format=f, widths={"m": {"80": 1.0}})) + "\n"
            for f in ("nvfp4", "q4k")))
        # One call of the board, and the same one of another board, are in the frozen archive.
        with gzip.open(root / "train.jsonl.gz", "wt") as file:
            for pci in (0x2684, 0x2704):
                query = dict(shape, format="q4k", tokens=1, pci_id=pci)
                del query["models"]
                print(json.dumps({"query": query}), file=file)
        log = root / "log"

        def board(*more, pci="0x2684", **env):
            log.write_text("")
            said = io.StringIO()
            argv = ["relative_board.py", "--pci-id", pci, "--run", str(root / "run"), "--analyzer",
                    str(root / "host"), "--tuner", str(root / "tuner"), "--census",
                    str(root / "census.jsonl"), "--races", str(root / "races"), *more]
            env = {"LOG": str(log), "DIGEST": "a" * 64, "ARCH": "89", **env}
            with patch.multiple(relative_board, CHUNK=10, FROZEN=root / "train.jsonl.gz"), \
                    patch.object(sys, "argv", argv), patch.dict(os.environ, env), \
                    contextlib.redirect_stdout(said):
                try:
                    relative_board.main()
                except SystemExit as stop:
                    said.write(str(stop.code))
            raced = sorted({Path(line).parent.name for line in log.read_text().splitlines()})
            return said.getvalue(), raced

        # A recorded width outside the base grid is admitted for q4k only.
        widths = len(relative_census.SERVED_WIDTHS) + 1
        wide = sum(t > 16 for t in relative_census.SERVED_WIDTHS) + 1
        calls = 2 * widths - wide - 1
        chunks = -(-calls // 10)
        every = [f"chunk-{i:03}" for i in range(chunks)]
        for env, error in (({"pci": "0x9999"}, "no facts of PCI device 0x9999"),
                           ({"pci": "0x2204"}, "a build for SM89 and 0x2204"),
                           ({"ARCH": "70"}, "SM70 has no tensor mma.sync")):
            said, raced = board("--plan", **env)
            self.assertIn(error, said)
            self.assertEqual(raced, [])
        said, raced = board("--plan")
        self.assertIn(f"{calls} of {2 * widths} census calls race on this build, "
                      f"{wide} nvfp4 calls have no menu, 1 are in train.jsonl.gz", said)
        self.assertEqual((raced, (root / "run").exists()), ([], False))
        self.assertNotIn("timed other kernels", said)
        self.assertIn("SM89 timed other kernels", board("--plan", DIGEST="b" * 64)[0])
        # A trial races the head of the first chunk, which the full run then does not take for it.
        said, raced = board("--calls", "3")
        self.assertIn("a trial of 3 races is complete", said)
        self.assertEqual((raced, (root / "races").exists()), (every[:1], False))
        # The second chunk fails: the first is kept, and the same command does not race it again.
        said, raced = board(DIE="chunk-001")
        self.assertIn(f"chunk 2 of {chunks} failed", said)
        self.assertEqual((raced, (root / "races").exists()), (every[:2], False))
        # A chunk cut short is raced again, whatever its files are called.
        said, raced = board(DIE="chunk-002")
        self.assertEqual(raced, every[1:3])
        cut = root / "run/chunk-001/fit-races.jsonl.gz"
        cut.write_bytes(cut.read_bytes()[:-20])
        # Races of another build are refused before the GPU is asked for anything.
        said, raced = board(DIGEST="b" * 64)
        self.assertIn("holds races of another build", said)
        self.assertEqual(raced, [])
        said, raced = board()
        self.assertEqual(raced, every[1:], said)
        archive = root / "races/89-ad102-2684.jsonl.gz"
        self.assertIn(f"the archive is {archive}", said)
        with gzip.open(archive, "rt", encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]
        self.assertEqual((len(rows), {row["device"] for row in rows}), (calls, {"ad102:128sm"}))
        timed = {(r["query"]["format"], r["query"]["tokens"]) for r in rows}
        self.assertNotIn(("q4k", 1), timed)
        self.assertIn(("q4k", 80), timed)
        self.assertNotIn(("nvfp4", 80), timed)
        # A finished run only packs, and never writes over other races of the board.
        before = archive.read_bytes()
        self.assertEqual(board()[1], [])
        self.assertEqual(archive.read_bytes(), before)
        archive.write_bytes(b"other races")
        self.assertIn("is left as it is", board()[0])
        self.assertEqual(archive.read_bytes(), b"other races")

    def test_the_checked_in_archives_are_what_the_packer_writes(self):
        for path in sorted((ROOT / "tools/bench/data/relative/races").glob("*.jsonl.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as file:
                rows = [json.loads(line) for line in file]
            self.assertEqual(relative_board.pack(rows), (path.name, path.read_bytes()), path.name)


class RelativeDataReadmeTest(unittest.TestCase):
    def test_it_lists_the_archives_and_the_census_as_they_are(self):
        data = ROOT / "tools/bench/data/relative"
        text = (data / "README.md").read_text(encoding="utf-8")
        listed = {name: (int(rows.replace(",", "")), digest) for name, rows, digest in re.findall(
            r"^\| (\S+\.gz) \| ([\d,]+) \| `([0-9a-f]{64})` \|$", text, re.M)}
        held = {}
        for path in data.rglob("*.jsonl.gz"):
            if path.name == "field.jsonl.gz":
                continue  # a separate evaluation set, with a section of its own
            raw = path.read_bytes()
            held[path.relative_to(data).as_posix()] = (gzip.decompress(raw).count(b"\n"),
                                                       hashlib.sha256(raw).hexdigest())
        self.assertEqual(listed, held)
        census = relative_census.read(data / "census.jsonl")
        self.assertIn(f"{len(census):,} projection shapes, {sum(map(bool, census.values()))} of "
                      "them recorded", " ".join(text.split()))


class RelativeCensusTest(unittest.TestCase):
    SERVED = ("q4k", "a8", "store", 6144, 3840)

    def test_a_recorded_shape_is_served_and_raced_at_every_round_width(self):
        record = ("generic.q4k.a8.store.decode.l1 r8.w4r1 1 6144 3840\n"
                  "capture.7.generic.q4k.a8.store.decode.l2 rmma.m1.n1.w1x4 6 6144 3840\n"
                  "generic.q6k.a8.swiglu.prefill.l1 tiled.0 512 2048 3840\n"
                  "attn_input a16 1 2048 3840\n")
        self.assertEqual(relative_census.recorded_shapes(record), {self.SERVED})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "census.jsonl"
            spread = ("bf16", "a16", "add", 2048, 2048)
            models = {"b/model:Q4": 24, "a/model:Q4": 3}
            relative_census.write(path, {spread: {}, self.SERVED: models}, {})
            census = relative_census.read(path)
            self.assertEqual(list(census.items()), [(spread, {}), (self.SERVED, models)])
            self.assertIn('"models": {"a/model:Q4": 3, "b/model:Q4": 24}', path.read_text())
            calls = list(relative_census.calls(path, 9860))
            self.assertEqual(len(calls), len(relative_census.SPREAD_WIDTHS) +
                             len(relative_census.SERVED_WIDTHS))
            self.assertEqual(calls[0], {"format": "bf16", "policy": "a16", "epilogue": "add",
                                        "n": 2048, "k": 2048, "pci_id": 9860, "tokens": 1})
            self.assertEqual(calls[-1]["tokens"], 128)
            self.assertEqual(relative_census.layers(census, calls[-1]), 24)
            self.assertEqual(relative_census.layers(census, {"format": "q4k", "n": 6144,
                                                             "k": 3840}), 24)
            self.assertEqual(relative_census.layers(census, calls[0]), 0)
            self.assertEqual(relative_census.layers(census, dict(calls[-1], n=1024)), 0)
            self.assertEqual(relative_census.members(path),
                             {"a/model:Q4": {self.SERVED: 3}, "b/model:Q4": {self.SERVED: 24}})
            named = Path(temp) / "named.jsonl"
            named.write_text('{"format": "q4k", "policy": "a8", "epilogue": "store", "n": 6144, '
                             '"k": 3840, "models": {"gemma": 24, "qwen": 2}, '
                             '"widths": {"qwen": {"6": 0.75, "32": 0.25}}}\n'
                             '{"format": "bf16", "policy": "a16", "epilogue": "add", "n": 2048, '
                             '"k": 2048}\n')
            shape = ("q4k", "a8", "store", 6144, 3840)
            models = relative_census.members(named)
            self.assertEqual(models, {"gemma": {shape: 24}, "qwen": {shape: {6: 1.5, 32: 0.5}}})
            query = {"format": "q4k", "n": 6144, "k": 3840, "tokens": 6}
            self.assertEqual(relative_census.round_calls(models["gemma"], query), 24)
            self.assertEqual(relative_census.round_calls(models["qwen"], query), 1.5)
            self.assertEqual(relative_census.round_calls(models["qwen"], dict(query, tokens=8)), 0)
            path.write_text(path.read_text() * 2)
            with self.assertRaisesRegex(ValueError, "duplicate census shape"):
                relative_census.read(path)

    def test_calls_append_observed_widths_once_for_their_own_shape(self):
        other = ("q4k", "a8", "add", 6144, 3840)
        spread = ("q6k", "a8", "store", 6144, 3840)
        census = {self.SERVED: {"a": 24, "b": 2}, other: {"a": 1}, spread: {}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "census.jsonl"

            def queries(*options):
                args = ["relative_census.py", "--census", str(path), "calls", "--pci-id", "0x2684",
                        *options]
                output = io.StringIO()
                with patch.object(sys, "argv", args), contextlib.redirect_stdout(output):
                    relative_census.main()
                return [json.loads(line) for line in output.getvalue().splitlines()]

            relative_census.write(path, census, {})
            base = queries()
            self.assertEqual(queries("--extra-widths"), [])
            widths = {self.SERVED: {"a": {"80": 0.1, "9": 0.2, "6": 0.7},
                                    "b": {"9": 0.2, "112": 0.8, "42": 0.0}},
                      other: {"a": {"42": 0.5, "0": 0.25, "129": 0.25}}}
            relative_census.write(path, census, widths)
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                expanded = queries()
                self.assertEqual(queries("--extra-widths"), expanded[len(base):])
            # Keep completed chunks valid. Neither the base grid nor a repeated width is doubled.
            self.assertEqual(expanded[:len(base)], base)
            self.assertEqual(expanded[len(base):],
                             [dict(zip(relative_census.SHAPE, shape), pci_id=0x2684, tokens=t)
                              for shape, t in [(other, 42), (self.SERVED, 9), (self.SERVED, 80),
                                               (self.SERVED, 112)]])
            self.assertIn("129", errors.getvalue())

    def test_width_shares_count_every_load_alike_and_survive_a_rewrite(self):
        one = ("capture.1.generic.q4k.a8.store.decode.l1 r8.w4r1 6 6144 3840\n"
               "capture.2.generic.q4k.a8.store.decode.l1 r8.w4r1 1 6144 3840\n"
               "capture.2.generic.q4k.a8.store.decode.l1 rmma.m1.n1.w1x4 1 6144 3840\n"
               "generic.q4k.a8.store.decode.l1 r8.w4r1 5 6144 3840\n"
               "capture.3.generic.q6k.a8.add.decode.l1 r8.w4r1 6 3840 6144\n")
        eight = "capture.1.generic.q4k.a8.store.decode.l8 ggml_mmq 32 6144 3840\n"
        # Three of four rounds of the first load at six tokens; the second, a tenth as
        # long, all at 32. The never replayed graph and the uncaptured launch count nothing.
        loads = [(one, "100 1\n101 1\n102 1\n103 2\n"), (eight, "7 1\n" * 40)]
        shares = relative_census.width_shares(loads)
        self.assertEqual(shares, {self.SERVED: {"1": 0.125, "6": 0.375, "32": 0.5}})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "census.jsonl"
            census = {self.SERVED: {"qwen": 24, "gemma": 2}, ("bf16", "a16", "add", 8, 8): {}}
            widths = {self.SERVED: {"qwen": shares[self.SERVED], "gone": {"1": 1.0}}}
            relative_census.write(path, census, widths)
            self.assertEqual(relative_census.read(path), census)
            self.assertEqual(relative_census.read_widths(path),
                             {self.SERVED: {"qwen": shares[self.SERVED]}})
            calls = relative_census.members(path)
            self.assertEqual(calls["qwen"][self.SERVED], {1: 3.0, 6: 9.0, 32: 12.0})
            self.assertEqual(calls["gemma"][self.SERVED], 2)

    def test_layers_are_the_weights_of_the_shape_in_the_artifact(self):
        formats = relative_census.route_formats()
        self.assertEqual((formats["ggml_iq4_xs"], formats["q8_g32_fp16"], formats["bf16"]),
                         ("iq4xs", "q8", "bf16"))
        self.assertNotIn("fp32", formats)
        weight = lambda kind, rows, k: {"format": kind, "shape": [rows, k]}
        conversion = {"methods": [*[weight("ggml_q4_k", 6144, 3840)] * 3,
                                  *[weight("ggml_q4_k", 30720, 3840)] * 2,
                                  weight("ggml_q6_k", 6144, 3840), weight("fp32", 6144, 3840),
                                  {"format": "ggml_q4_k", "shape": [3840]}]}
        count = relative_census.weights([conversion, {"methods": []}], formats)
        self.assertEqual(count, {("q4k", 6144, 3840): 3, ("q4k", 30720, 3840): 2,
                                 ("q6k", 6144, 3840): 1})
        self.assertEqual(relative_census.layers_of(self.SERVED, count), 3)
        # A fused gate and up call has the rows of one of the two, an unfused one of both.
        self.assertEqual(relative_census.layers_of(("q4k", "a8", "swiglu", 15360, 3840), count), 2)
        self.assertEqual(relative_census.layers_of(("q4k", "a8", "store", 30720, 3840), count), 2)
        # A drafter's weight is in its own artifact: named with it, or reported.
        self.assertEqual(relative_census.layers_of(("q4k", "a8", "store", 1024, 3840), count), 0)

    def test_the_checked_in_census_names_every_served_shape_s_layers(self):
        census = relative_census.read(relative_census.CENSUS)
        served = [models for models in census.values() if models]
        self.assertTrue(served and len(served) < len(census))
        self.assertTrue(all(layers >= 1 for models in served for layers in models.values()))
        self.assertGreater(max(max(models.values()) for models in served), 1)


class RelativeFitDigestTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)

    def test_native_exporter_matches_the_checkout_and_names_its_menu(self):
        digest = "d" * 64
        reply = dict(fit_arch=89, fit_source_sha256=digest, fit_kernel_sha256="b" * 64,
                     fit_candidates=["a", "b"],
                     shortlist=[])
        self.assertEqual(fit_menu(reply, 89, digest), {"a", "b"})
        # The races may have timed earlier kernels: the fit records theirs, not the exporter's.
        self.assertEqual(fit_menu(dict(reply, fit_kernel_sha256="e" * 64), 89, digest), {"a", "b"})
        for bad in [{}, dict(reply, fit_source_sha256="e" * 64), dict(reply, fit_arch=86),
                    dict(reply, fit_candidates=["a", "a"]), dict(reply, fit_candidates="ab")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fit_menu(bad, 89, digest)

    def test_scope_is_the_widest_race_of_each_architecture_and_format(self):
        races = [(86, dict(format="q4k", tokens=8)), (86, dict(format="q4k", tokens=32)),
                 (86, dict(format="bf16", tokens=4)), (89, dict(format="q4k", tokens=16))]
        cells = fit_scope(races)
        self.assertEqual(cells, [((86, "bf16"), 4), ((86, "q4k"), 32), ((89, "q4k"), 16)])
        lines = scope_lines(cells)
        self.assertEqual(lines[2:-1], ['    {86, "bf16", 4},', '    {86, "q4k", 32},',
                                       '    {89, "q4k", 16},'])
        with self.assertRaises(ValueError):
            scope_lines([])

    def test_a_width_limit_holds_for_its_format_and_is_named_in_the_header(self):
        limits = race_limits(["64", "nvfp4=16"])
        self.assertEqual(limits, {None: 64, "nvfp4": 16})
        taken = [(form, tokens) for form in ("nvfp4", "q4k") for tokens in (16, 17, 64, 65)
                 if within(limits, dict(format=form, tokens=tokens))]
        self.assertEqual(taken, [("nvfp4", 16), ("q4k", 16), ("q4k", 17), ("q4k", 64)])
        self.assertTrue(within(race_limits([]), dict(format="q4k", tokens=4096)))
        self.assertEqual(limit_lines(limits), ["// Races wider than 64 tokens left out.",
                                               "// nvfp4 races wider than 16 tokens left out."])
        self.assertEqual(limit_lines({}), [])
        for bad in (["0"], ["nvfp4="], ["nvfp4=x"], ["16", "32"], ["nvfp4=16", "nvfp4=17"]):
            with self.subTest(arguments=bad), self.assertRaisesRegex(ValueError, "--max-tokens"):
                race_limits(bad)

    def test_the_inputs_of_a_fit_are_seen_a_family_at_a_time(self):
        def race(tokens, k, *routes, arch=86):
            return dict(arch=arch, query=dict(format="q4k", policy="a8", tokens=tokens, k=k),
                        times_us=dict.fromkeys(routes, 1.0))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "races.gz"
            with gzip.open(path, "wt", encoding="utf-8") as file:
                file.writelines(json.dumps(row) + "\n" for row in (
                    race(4, 512, "rmma.b", "rmma.a", "r8.a"), race(4, 256, "rmma.c"),
                    race(8, 512, "rmma.a"), race(4, 512, "rmma.a", arch=89)))
            sample = input_sample([path])
        # One route of a family at a width, of the first query by its text.
        self.assertEqual([(q["tokens"], q["k"], routes) for q, routes in sample[86]],
                         [(4, 256, ["rmma.c"]), (4, 512, ["r8.a"]), (8, 512, ["rmma.a"])])
        self.assertEqual(len(sample[89]), 1)
        self.assertEqual(input_requests(sample[89])[0]["features_for"], ["rmma.a"])
        answers = [dict(relative_inputs=[[1.0, 2.0]]), dict(relative_inputs=[None]),
                   dict(relative_inputs=[[0.5]])]
        identity = input_digest(sample[86], answers)
        self.assertEqual(input_digest(sample[86], json.loads(json.dumps(answers))), identity)
        for changed in ([1.0, 2.5], None):
            self.assertNotEqual(
                input_digest(sample[86], [dict(relative_inputs=[changed]), *answers[1:]]), identity)

    def test_the_replay_says_whether_moved_inputs_are_listed_or_fitted(self):
        def call(tokens, **times):
            return dict(query=dict(pci_id=0x2204, format="q4k", policy="a8", tokens=tokens),
                        times_us=times)
        rows = [call(4, a=100.0, b=100.9), call(8, a=100.0, b=101.0), call(12, a=10.0, b=12.0),
                call(12, a=10.0, b=10.0)]
        # Within the gate as a group, and a route the stored race lacks moves a call alone.
        before = ["a", "a", "a", "a"]
        self.assertEqual(relative_replay.compare(rows, before, ["b", "b", "a", "c"]), (3, []))
        self.assertIn("list the new digest", relative_replay.verdict(rows, before, before))
        moved, worse = relative_replay.compare(rows, before, ["a", "a", "b", "b"])
        self.assertEqual((moved, [(key, round(ratio, 2)) for key, ratio in worse]),
                         (2, [((0x2204, "to 16", "q4k", "a8"), 1.1)]))
        said = relative_replay.verdict(rows, before, ["a", "a", "b", "b"])
        self.assertIn("2 of 4 first candidates", said)
        self.assertIn("fit again", said)

    def test_the_first_candidates_of_the_fit_are_those_of_its_races(self):
        for arch in (75, 86, 89, 120):
            self.assertEqual(len(relative_replay.stored(arch)),
                             sum(1 for _ in relative_replay.races(arch)))

    def test_checked_in_fit_carries_the_scope_of_its_archive(self):
        # The table is derived, never typed: the fit in the tree states the scope of the
        # archives its header names, through the functions the fitter writes it with.
        fit = (ROOT / GENERIC / "relative_model.inc").read_text(encoding="utf-8")
        header = fit.split("constexpr", 1)[0]
        named = re.findall(r"^// Races (?:of earlier kernels )?SHA-256 ([0-9a-f]{64})$", header,
                           re.M)
        limits = {form or None: int(tokens) for form, tokens in
                  re.findall(r"^// (?:(\w+) r|R)aces wider than (\d+) tokens left out\.$",
                             header, re.M)}
        self.assertIn("\n".join(["", *limit_lines(limits), ""]), header)
        data = ROOT / "tools/bench/data/relative"
        stored = {hashlib.sha256(path.read_bytes()).hexdigest(): path
                  for path in [data / "train.jsonl.gz", *sorted(data.glob("**/races/*.gz")),
                               *sorted(data.glob("**/rounds/*.gz"))]}
        self.assertTrue(named)
        self.assertLessEqual(set(named), set(stored))
        races = []
        for digest in named:
            with gzip.open(stored[digest], "rt", encoding="utf-8") as archive:
                races += [(row["arch"], row["query"]) for row in map(json.loads, archive)
                          if within(limits, row["query"])]
        scope = fit[fit.index("// The races' scope"):fit.index("// The boards the races timed")]
        boards = fit[fit.index("// The boards the races timed"):fit.index("// The score lead")]
        cells = {(int(arch), form): int(tokens) for arch, form, tokens in
                 re.findall(r'^    \{(\d+), "(\w+)", (\d+)\},$', scope, re.M)}
        self.assertEqual(sorted(cells.items()), fit_scope(races))
        self.assertEqual("\n".join(scope_lines(sorted(cells.items()))) + "\n", scope)
        # The board tables too, through the function the fitter writes them with: every
        # architecture of the scope has its raced boards, no more of them than its races
        # name PCI ids, and a width is carried past them only where a second board made the
        # carry measurable.
        held = {(int(arch), tuple(float(v.rstrip("f")) for v in inputs.split(", "))): name
                for arch, inputs, name in
                re.findall(r"^    \{(\d+), \{([^}]+)\}\}, // (\S+)$", boards, re.M)}
        carried = [(int(arch), int(low), int(high) or None) for arch, low, high in
                   re.findall(r"^    \{(\d+), (\d+), (\d+)\},$", boards, re.M)]
        ids = collections.defaultdict(set)
        for arch, query in races:
            ids[arch].add(query["pci_id"])
        count = collections.Counter(arch for arch, _ in held)
        self.assertEqual(set(count), {arch for arch, _ in cells})
        for arch, boards_of in count.items():
            self.assertLessEqual(boards_of, len(ids[arch]), arch)
        self.assertLessEqual({arch for arch, _, _ in carried},
                             {arch for arch, boards_of in count.items() if boards_of > 1})
        self.assertEqual("\n".join(board_lines(held, carried)) + "\n", boards)

    def test_training_rows_cannot_inherit_the_current_exporter_identity(self):
        for arch in (None, True, 86.0, "86", -1):
            with self.subTest(arch=arch), self.assertRaisesRegex(ValueError, "architecture"):
                measurement_identity(dict(arch=arch, fit_kernel_sha256="b" * 64))
        for value in (None, 42, "a" * 63, "g" * 64):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "measurement"):
                measurement_identity(dict(arch=86, fit_kernel_sha256=value))
        self.assertEqual(measurement_identity(dict(arch=86, fit_kernel_sha256="d" * 64)), "d" * 64)
        with self.assertRaisesRegex(ValueError, "measurement"):
            measurement_identity(dict(arch=86))

    def cmake_digest(self, root, *, check=True, function="ninferno_relative_fit_digest"):
        self.assertIsNotNone(CMAKE)
        script = self.temp / "digest.cmake"
        script.write_text(
            "cmake_minimum_required(VERSION 3.28)\n"
            f'include("{MODULE.as_posix()}")\n'
            f'{function}("${{REPO}}" digest)\n'
            'message("${digest}")\n',
            encoding="utf-8",
        )
        return subprocess.run(
            [CMAKE, f"-DREPO={root.as_posix()}", "-P", str(script)],
            text=True, capture_output=True, check=check,
        )

    def assert_same_digest(self, root):
        digest = kernel_digest(root)
        self.assertEqual(self.cmake_digest(root).stderr.strip(), digest)
        return digest

    def assert_same_duel_digest(self, root):
        digest = duel_digest(root)
        self.assertEqual(self.cmake_digest(root, function="ninferno_duel_digest").stderr.strip(),
                         digest)
        return digest

    def assert_same_ring_digest(self, root):
        digest = ring_digest(root)
        self.assertEqual(self.cmake_digest(root, function="ninferno_ring_digest").stderr.strip(),
                         digest)
        return digest

    def test_the_reviewed_kernels_are_read_from_their_list(self):
        root = self.temp / "reviewed"
        path = root / GENERIC / "relative_fit_aged.txt"
        path.parent.mkdir(parents=True)
        read = "ninferno_relative_fit_reviewed"
        path.write_text("# 75 aa  a comment\n\n86 0a1b  why; not\nring ff  why\n", encoding="utf-8")
        self.assertEqual(self.cmake_digest(root, function=read).stderr.strip(),
                         "86:0a1b,ring:ff,")
        # A line without its reason is no review.
        path.write_text("86 0a1b\n", encoding="utf-8")
        refused = self.cmake_digest(root, function=read, check=False)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("Invalid line of relative_fit_aged.txt", refused.stderr)

    def make_tree(self, name, line_end):
        root = self.temp / name
        files = {
            RULES: f"# input rules\n{GENERIC}/*.h\n{GENERIC}/common/schedule.h\n",
            f"{GENERIC}/common/schedule.h": "constexpr int kRows = 16;\n",
            f"{GENERIC}/common/SHADOW.H": "ignored\n",
            f"{GENERIC}/relative_model.inc": 'const char *digest = "old";\n',
        }
        for path, content in files.items():
            path = root / path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode().replace(b"\n", line_end))
        return root

    def test_checked_in_inputs(self):
        paths = selected_inputs(ROOT)
        for path in (RULES, f"{GENERIC}/generic_gemm_launch.cuh", f"{GENERIC}/generic_r8.cu",
                     f"{GENERIC}/ggml_mmq/ggml_vec.cu", "src/ops/common/mma.cuh",
                     "src/core/pdl.cuh", f"{GENERIC}/rmma_geometry.h",
                     "third_party/ggml-quants/src/ggml-cuda/mmq.cuh"):
            self.assertIn(path, paths)
        # Shared headers and unrelated families changed in #1609. The host checks
        # the active build's dense snapshot and probes, not the whole source tree.
        for path in ("src/core/device.h", "src/core/data/gpu_facts.json", "include/ninferno/types.h",
                     "include/ninferno/ops/moe.h", "src/ops/moe/moe_internal.h",
                     "src/ops/moe/moe_plan.cpp", f"{GENERIC}/relative_model.inc",
                     f"{GENERIC}/relative_score.cpp", f"{GENERIC}/data/kernel_facts/sm_86.txt"):
            self.assertNotIn(path, paths)
        self.assertEqual(paths, sorted(set(paths)))
        # The ring tile is timed by the duels of a start, not by the races of a fit.
        self.assertEqual([path for path in paths if "generic_ring" in path], [])
        self.assertNotIn("RING", (ROOT / GENERIC / "compiled_codecs.h").read_text(encoding="utf-8"))
        self.assert_same_digest(ROOT)

    def test_the_ring_tile_and_own_kernels_change_the_duels_kernels_and_not_the_fit_s(self):
        root = self.make_tree("duel", b"\n")
        own = root / "src/ops/linear/q8"
        own.mkdir(parents=True)
        kernels = [root / GENERIC / name for name in
                   ("generic_ring.cpp", "generic_ring_q4k.cu", "generic_ring_shape.h")]
        kernels += [own / name for name in ("q8.cu", "q8_mma.cuh", "q8_plan.h")]
        for path in kernels:
            path.write_bytes(b"a kernel\n")
        fit, duel = self.assert_same_digest(root), self.assert_same_duel_digest(root)
        for path in (*kernels, root / GENERIC / "generic_ring_nvfp4.cu", own / "q8_wide.cu"):
            with self.subTest(name=path.name):
                path.write_bytes(b"another kernel\n")
                self.assertEqual(self.assert_same_digest(root), fit)
                self.assertNotEqual(self.assert_same_duel_digest(root), duel)
                duel = duel_digest(root)
        (root / GENERIC / "common/schedule.h").write_bytes(b"constexpr int kRows = 32;\n")
        self.assertNotEqual(self.assert_same_digest(root), fit)
        self.assertEqual(self.assert_same_duel_digest(root), duel)
        # The tile's own identity reads its sources and no other kernel's.
        ring = self.assert_same_ring_digest(root)
        (own / "q8.cu").write_bytes(b"a third kernel\n")
        self.assertEqual(self.assert_same_ring_digest(root), ring)
        kernels[0].write_bytes(b"a third kernel\n")
        self.assertNotEqual(self.assert_same_ring_digest(root), ring)
        self.assert_same_ring_digest(ROOT)
        # Every source of an op's own kernels is there: the list of ops names those that run one.
        self.assert_same_duel_digest(ROOT)
        paths = duel_inputs(ROOT)
        launchers = {path for folder in ("linear", "wrapper")
                     for path in (ROOT / "src/ops" / folder).glob("*.cpp")
                     if re.search(r"\brun_(own|registered)\(", path.read_text(encoding="utf-8"))}
        self.assertEqual({path.stem for path in launchers}, set(OWN))
        for op in OWN:
            self.assertTrue(any(path.startswith(f"src/ops/{op}/q8/") for path in paths), op)

    def test_portable_and_tracks_source_changes(self):
        lf = self.make_tree("tree one", b"\n")
        crlf = self.make_tree("tree two", b"\r\n")
        baseline = self.assert_same_digest(lf)
        self.assertEqual(self.assert_same_digest(crlf), baseline)
        (crlf / GENERIC / "relative_model.inc").write_bytes(b"updated fit")
        self.assertEqual(self.assert_same_digest(crlf), baseline)
        path = crlf / GENERIC / "common/schedule.h"
        path.write_bytes(b"constexpr int kRows = 32;\n")
        changed = self.assert_same_digest(crlf)
        self.assertNotEqual(changed, baseline)
        path.with_name("second.h").write_bytes(b"constexpr int kColumns = 64;\n")
        self.assertNotEqual(self.assert_same_digest(crlf), changed)

    def test_rejects_generated_or_missing_input(self):
        root = self.make_tree("tree", b"\n")
        for path, message in (
            ("relative_model.inc", "Invalid relative-fit input"),
            ("missing.h", "Missing relative-fit input"),
        ):
            with self.subTest(path=path):
                (root / RULES).write_bytes(f"{GENERIC}/{path}\n".encode())
                with self.assertRaisesRegex(ValueError, message):
                    kernel_digest(root)
                result = self.cmake_digest(root, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmake", default=shutil.which("cmake"))
    args, unittest_args = parser.parse_known_args()
    if not args.cmake:
        parser.error("cmake executable required")
    CMAKE = args.cmake
    unittest.main(argv=[sys.argv[0], *unittest_args])
