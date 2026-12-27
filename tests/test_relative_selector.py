"""Host-only CLI checks. Run with the analyzer executable and optionally its build arch."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/bench"))
import relative_fit_trees


BOARDS = {75: 0x1E07, 86: 0x2204, 89: 0x2782, 120: 0x2C02}
TILE = "rmma.m1.n1.w1x4"
# The rule that gives the ring tile a verify whole, ahead of the ranking and of the evidence walk.
RING = "ring-verify-rule"


def projection(pci_id, **options):
    base = dict(pci_id=pci_id, format="q4k", n=4096, k=4096, tokens=4, policy="a8")
    return dict(base, **options)


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


class RelativeSelector(unittest.TestCase):
    binary = None
    arch = None

    @classmethod
    def query(cls, rows, status=0):
        result = subprocess.run(
            [cls.binary, "route-analyzer", "--execution", "--launch", "graph"],
            input="".join(json.dumps(r) + "\n" for r in rows), text=True, capture_output=True)
        if result.returncode != status:
            raise AssertionError((result.returncode, result.stderr, result.stdout[:1000]))
        answers = [json.loads(line) for line in result.stdout.splitlines()]
        if len(answers) != len(rows):
            raise AssertionError(f"{len(answers)} answers for {len(rows)} requests")
        return answers

    @classmethod
    def setUpClass(cls):
        if not cls.binary:
            raise unittest.SkipTest("requires ninferno_route_analyzer_host")
        probes = [projection(pci, relative=True, features_for=[TILE]) for pci in BOARDS.values()]
        answers = cls.query(probes)
        matched = [cc for cc, a in zip(BOARDS, answers) if a["relative_inputs"][0] is not None]
        if cls.arch is not None:
            expected = [cls.arch] if cls.arch in BOARDS else []
            if matched != expected:
                raise AssertionError(f"build {cls.arch} returned features for {matched}")
        if len(matched) > 1:
            raise AssertionError(f"features crossed build architectures: {matched}")
        for cc, answer in zip(BOARDS, answers):
            if cc not in matched and (answer["shortlist"] or answer["relative_scores"]):
                raise AssertionError(f"ranked a mismatched architecture: {cc}")
        if not matched:
            raise unittest.SkipTest("relative scoring unavailable for this build")
        cls.pci = BOARDS[matched[0]]
        cls.fitted = matched[0]
        state = answers[list(BOARDS).index(matched[0])]["relative_fit"]
        if state == "stale":
            base = projection(cls.pci)
            evidence, inactive = cls.query([base, dict(base, relative=True,
                features_for=[TILE], fit_candidates=True)])
            if (inactive["shortlist"] or inactive["relative_scores"] or
                    inactive["executed"] != evidence["executed"] or
                    inactive["authority"] != evidence["authority"] or
                    not inactive["fit_candidates"] or inactive["relative_inputs"][0] is None):
                raise AssertionError("stale fit must preserve Evidence and unscored admission")
            print("Relative model stale. Verified fallback and raw admission. Skipping ranked cases.",
                  file=sys.stderr)
            raise unittest.SkipTest("relative fit is stale, Evidence remains active")
        if state != "active":
            raise AssertionError(f"unexpected relative fit state {state}")

    def ranked(self, answer, *, diagnostic=False):
        routes, scores = answer["shortlist"], answer["relative_scores"]
        self.assertEqual(answer["route_policy"], "relative")
        self.assertTrue(routes)
        abstain = answer["relative_abstain"]
        if diagnostic:
            self.assertEqual(abstain, "unverified")
        if answer["authority"] in (RING, "ring-depth-rule", "ring-stream-rule"):
            # The ranking is listed all the same.
            self.assertTrue(answer["executed"].startswith("ring"))
        elif abstain == "none":
            self.assertEqual(answer["authority"], "relative")
            self.assertEqual(answer["evidence"], "predicted")
            self.assertEqual(answer["demotion"], "none")
            self.assertEqual(answer["asked"], routes[0])
            self.assertEqual(answer["executed"], routes[0])
        else:
            # The evidence walk's route stands: unverified facts, or a first candidate of
            # another kernel family whose lead over it is inside the fit's margin.
            self.assertIn(abstain, ("unverified", "margin"))
            self.assertNotEqual(answer["authority"], "relative")
        if abstain == "margin":
            lead = scores[routes.index(answer["asked"])] - scores[0]
            self.assertNotEqual(answer["asked"], routes[0])
            self.assertTrue(0 <= lead < answer["fit_margin"])
        self.assertEqual(len(routes), len(set(routes)))
        self.assertEqual(len(scores), len(routes))
        self.assertTrue(all(finite(score) for score in scores))
        pairs = list(zip(scores, routes))
        self.assertEqual(pairs, sorted(pairs))
        return routes

    def test_the_score_is_the_sum_of_the_stored_trees(self):
        # The fitter validates its trees and reads the margin off them, so the engine ranks
        # by exactly their sum. Long grids on a board of few SMs and short ones alike.
        fit = relative_fit_trees.read(
            (ROOT / "src/ops/generic/relative_model.inc").read_text(encoding="utf-8"))
        calls = [projection(self.pci, n=n, k=k, tokens=tokens, epilogue=epilogue, relative=True)
                 for n, k, epilogue in ((4096, 4096, "store"), (17408, 5120, "swiglu"),
                                        (65536, 2048, "store"), (5120, 17408, "add"))
                 for tokens in (1, 6, 16)]
        ranked = self.query(calls)
        listed = self.query([dict(call, features_for=answer["shortlist"])
                             for call, answer in zip(calls, ranked)])
        compared = 0
        for call, answer in zip(calls, listed):
            self.assertTrue(answer["shortlist"], call)
            for route, engine, inputs in zip(answer["shortlist"], answer["relative_scores"],
                                             answer["relative_inputs"], strict=True):
                self.assertAlmostEqual(engine, relative_fit_trees.score(fit, inputs), delta=2e-3,
                                       msg=f"{route} of {call}")
                compared += 1
        self.assertGreater(compared, 60)

    def test_the_fit_was_raced_on_this_builds_kernels(self):
        # An aged fit keeps ranking, and nothing else would say so before a release ships it:
        # a kernel change either comes with its races or is listed with its reason.
        answer = self.query([projection(self.pci, relative=True, features_for=[TILE],
                                        fit_candidates=True)])[0]
        if answer["relative_fit_raced"]:
            return
        listed = [line.split()[:2] for line in
                  (ROOT / "src/ops/generic/relative_fit_aged.txt").read_text().splitlines()
                  if line.strip() and not line.startswith("#")]
        self.assertIn([str(self.fitted), answer["fit_kernel_sha256"]], listed,
                      "the dense kernels changed since the fit's races: race them and refit, "
                      "or list this build in src/ops/generic/relative_fit_aged.txt")

    def test_the_margin_guards_a_change_of_kernel_family_only(self):
        # Every outcome by its rule, over calls of the fit's own formats: a schedule of the
        # walk's own family needs no lead, another family needs the fit's margin.
        calls = [projection(self.pci, format=form, n=n, k=k, tokens=tokens, epilogue=epilogue)
                 for form in ("q4k", "q6k", "iq4xs", "q8")
                 for n, k, epilogue in ((4096, 4096, "store"), (5120, 5120, "store"),
                                        (5120, 17408, "add"), (17408, 5120, "swiglu"),
                                        (1024, 5120, "store"))
                 for tokens in (1, 2, 4, 6, 8, 12, 16)]
        walks = self.query(calls)
        answers = self.query([dict(call, relative=True) for call in calls])
        # The tool names a route's kernel family; the test reads no spelling.
        pairs = self.query([dict(call, features_for=[walk["executed"], answer["shortlist"][0]])
                            for call, walk, answer in zip(calls, walks, answers)])
        stood = yielded = rescheduled = 0
        for call, walk, answer, pair in zip(calls, walks, answers, pairs):
            routes = self.ranked(answer)
            if answer["authority"] == RING:
                self.assertEqual(walk["authority"], RING, call)
                self.assertEqual(answer["executed"], walk["executed"], call)
                continue
            if walk["authority"] == RING:
                self.assertEqual(call["format"], "q8", call)
                self.assertTrue(8 < call["tokens"] <= 32, call)
                self.assertEqual(answer["authority"], "relative", call)
            scores, held = answer["relative_scores"], walk["executed"]
            held_family, first_family = pair["relative_families"]
            changes = held_family != first_family
            inside = (changes and held in routes and
                      scores[routes.index(held)] - scores[0] < answer["fit_margin"])
            self.assertEqual((answer["relative_abstain"], answer["executed"]),
                             ("margin", held) if inside else ("none", routes[0]), call)
            self.assertEqual(answer["authority"] == "relative", not inside, call)
            stood += inside
            yielded += changes and not inside
            rescheduled += not changes and held != routes[0]
        self.assertGreater(stood, 0, "no call of the grid left the walk's family in place")
        self.assertGreater(yielded, 0, "no call of the grid changed the walk's family")
        self.assertGreater(rescheduled, 0, "no call of the grid changed the walk's schedule")

    def test_direct_tile_can_replace_a_separate_r8_quantizer(self):
        if self.fitted != 89:
            self.skipTest("requires the Ada fit")
        # At 32 rows r8.w4r1 uses eight CTAs. A long reduction lets the
        # direct tile match that grid and remove one kernel launch.
        deep = projection(0x2805, n=32, k=6144, tokens=4, relative=True)
        tile, = self.query([deep])
        self.assertEqual(tile["shortlist"][0], "r8.w4r1")
        self.assertEqual(tile["authority"], "ring-depth-rule")
        self.assertEqual(tile["executed"], "ring")
        self.assertEqual(tile["duel"][:2], ["ring", "r8.w4r1"])
        self.assertEqual(tile["demotion"], "none")

        # Losing one byte of workspace restores the prequantized R8 kernel.
        # With a shorter reduction the tile has only six CTAs, fewer than R8.
        for answer in self.query([
            dict(deep, workspace_bytes=tile["workspace_required"] - 1),
            dict(deep, lanes=2),
            projection(0x2684, n=32, k=3072, tokens=2, relative=True),
        ]):
            self.assertEqual(answer["authority"], "relative")
            self.assertEqual(answer["executed"], "r8.w4r1")
            self.assertTrue(answer["r8_prequantized"])
            self.assertEqual(answer["demotion"], "none")

    def test_a_short_int8_grid_keeps_the_ring_available_for_timing(self):
        if self.fitted not in (89, 120):
            self.skipTest("requires both the tile and the verify ranking")
        base = projection(self.pci, format="q8", n=2048, k=4096, tokens=16)
        calls = [dict(base, **change) for change in (
            {}, dict(tokens=8), dict(tokens=9), dict(tokens=32), dict(tokens=33),
            dict(n=17408), dict(policy="a16"), dict(format="q4k"), dict(format="q6k"),
            dict(n=1536, k=3072, tokens=9), dict(n=1536, k=3072),
            dict(n=1536, k=3072, tokens=32))]
        walks = self.query(calls)
        answers = self.query([dict(c, relative=True, features_for=[], fit_candidates=True)
                              for c in calls])
        # At 32 columns the Q8 tile and its quantizer issue at most 8680 instructions.
        # The 4070 Ti fixture has 3.2 bytes per SM clock, the 5080 fixture has 4.4.
        # Reading the tile's 34816 bytes covers those instructions only on the former.
        for i, (call, walk, answer) in enumerate(zip(calls, walks, answers)):
            if i >= 9 and self.pci != BOARDS[89]:
                self.assertEqual(answer["executed"], walk["executed"], call)
                continue
            self.assertEqual(walk["authority"], RING, call)
            self.assertIn(walk["executed"], answer["fit_candidates"], call)
            self.assertIn(walk["executed"], answer["fit_undescribed"], call)
            self.ranked(answer)
            if self.pci == BOARDS[89] and i in (9, 10, 11):
                self.assertEqual(answer["authority"], "relative", call)
                self.assertEqual(answer["executed"], answer["shortlist"][0], call)
            else:
                self.assertEqual(answer["authority"], RING, call)
                self.assertEqual(answer["executed"], walk["executed"], call)

    def test_the_short_grid_budget_counts_activation_reads(self):
        if self.fitted != 89:
            self.skipTest("requires the Ada fit")
        # A 32 MiB L2. Both candidates read a 3.19 MiB weight twice.
        # Each of 96 row warps reads the activation, 9 MiB total at
        # T=24 and 12 MiB at T=32. Only the first fits in half the L2.
        base = projection(0x2805, format="q8", n=1536, k=2048, tokens=32)
        calls = [dict(base, tokens=24), base, dict(base, n=1024, k=2560)]
        walks = self.query(calls)
        answers = self.query([dict(c, relative=True, features_for=[], fit_candidates=True)
                              for c in calls])
        for call, walk, answer, expected in zip(calls, walks, answers,
                                                 ("relative", RING, "relative")):
            self.assertEqual(walk["authority"], RING, call)
            self.assertIn(walk["executed"], answer["fit_candidates"], call)
            self.ranked(answer)
            self.assertEqual(answer["authority"], expected, call)

    def test_partial_second_vector_round(self):
        if self.fitted != 86:
            self.skipTest("requires the Ampere fit")
        # At T4 seven resident CTAs on each of 82 SMs cover 4592 rows.
        # At 4608 rows two groups repeat K, at 5248 every SM can work.
        case = projection(self.pci, n=4608, k=24576, tokens=4, format="iq3xxs", relative=True)
        full, extra, many, several = self.query([
            dict(case, n=4592), case, dict(case, n=5248), dict(case, lanes=2)])
        self.assertEqual(extra["authority"], "ring-stream-rule")
        self.assertEqual(extra["duel"][:2], ["ring", "ggml_vec"])
        self.assertEqual(extra["executed"], "ring")
        for answer in (full, many, several):
            self.assertEqual(answer["executed"], "ggml_vec")
            self.assertEqual(answer["authority"], "relative")

    def test_streaming_ring_keeps_the_vector_available(self):
        if self.fitted != 86:
            self.skipTest("requires the Ampere fit")
        # Same footprint and format. The long reduction gives the tile
        # room to spread K. A surplus of whole rows weakens this case.
        deep = projection(self.pci, n=4608, k=24576, tokens=3, relative=True)
        tile, wide = self.query([deep, dict(deep, n=24576, k=4608)])
        self.assertEqual(tile["authority"], "ring-stream-rule")
        self.assertEqual(tile["executed"], "ring")
        self.assertEqual(tile["shortlist"][0], "ggml_vec.mma")
        self.assertEqual(tile["duel"][:2], ["ring", tile["shortlist"][0]])
        self.assertEqual(wide["authority"], "relative")
        self.assertEqual(wide["executed"], wide["shortlist"][0])
        for answer in self.query([
            dict(deep, workspace_bytes=tile["workspace_required"] - 1),
            dict(deep, lanes=2),
        ]):
            self.assertEqual(answer["authority"], "relative")
            self.assertEqual(answer["executed"], tile["shortlist"][0])
            self.assertEqual(answer["demotion"], "none")
        for answer in self.query([dict(deep, tokens=1), dict(deep, policy="a16")]):
            self.assertNotEqual(answer["authority"], "ring-stream-rule")

    def test_a_narrow_ring_rechecks_its_workspace(self):
        if self.fitted != 89:
            self.skipTest("requires the Ada fit")
        base = projection(0x2805, format="q8", n=32, k=2048, tokens=4, relative=True)
        full, = self.query([base])
        self.assertEqual(full["authority"], "ring-depth-rule")
        need = full["workspace_required"]
        self.assertGreater(need, 0)
        exact, *short = self.query([dict(base, workspace_bytes=n)
                                    for n in (need, need - 1, 0, None)])
        self.assertEqual(exact["authority"], full["authority"])
        for answer in short:
            self.assertEqual(answer["authority"], "relative")
            self.assertEqual(answer["executed"], full["shortlist"][0])
            self.assertEqual(answer["demotion"], "none")

    def test_a_round_of_several_sequences_keeps_the_walks_matrix_kernel(self):
        # The ring tile takes the K-quants and the codebook formats from five tokens on, but for a
        # K of one superblock, which it does not read.
        calls = [projection(self.pci, format=form, n=n, k=k, tokens=tokens, lanes=8)
                 for forms, shapes, widths in (
                     (("q40", "q41", "q50", "q51"),
                      ((1024, 5120), (2048, 3840), (6144, 5120), (3840, 4096)), (16, 24, 32)),
                     (("iq4xs", "iq4nl", "iq3s", "iq3xxs"), ((1024, 256), (6144, 256)), (12, 16)))
                 for form in forms for n, k in shapes for tokens in widths]
        walks = self.query(calls)
        answers = self.query([dict(call, relative=True) for call in calls])
        alone = self.query([dict(call, relative=True, lanes=1) for call in calls])
        kept = 0
        for call, walk, answer, single in zip(calls, walks, answers, alone):
            self.assertNotEqual(single["relative_abstain"], "lanes", call)
            if walk["executed"] != "ggml_mmq":
                # No boundary to keep: the walk's own authorities left the matrix kernel.
                self.assertNotEqual(answer["relative_abstain"], "lanes", call)
                continue
            kept += 1
            self.assertEqual(answer["executed"], "ggml_mmq", call)
            if answer["shortlist"] and answer["shortlist"][0] != "ggml_mmq":
                self.assertEqual(answer["relative_abstain"], "lanes", call)
                self.assertNotEqual(answer["authority"], "relative", call)
        self.assertGreater(kept, 0, "the walk took the matrix kernel for no call of the grid")

    def test_a_wide_nvfp4_a16_call_keeps_its_summation_order(self):
        # From 17 tokens such a call takes one summation order at every width (the half-L2
        # rule), whatever a race says of another's speed. Where the rule gives a register
        # MMA, a token's order is its K split's, so the menu is the schedules of that split
        # and nothing else. Where it leaves the call to the prefill profile, nothing is ranked.
        split = lambda route: route.rsplit("x", 1)[1].split(".")[0]
        base = projection(self.pci, format="nvfp4", policy="a16", n=5120, k=5120)
        ranked = kept = 0
        for n, k in ((5120, 5120), (1024, 2048), (2048, 768), (43008, 5376)):
            for tokens in (17, 32, 64):
                call = dict(base, n=n, k=k, tokens=tokens)
                walk, answer, menu = self.query([
                    call, dict(call, relative=True),
                    dict(call, relative=True, features_for=[TILE], fit_candidates=True)])
                if walk["authority"] != "nvfp4-half-l2":
                    kept += 1
                    self.assertEqual(answer["relative_abstain"], "profile", call)
                    self.assertEqual((answer["executed"], answer["shortlist"]),
                                     (walk["executed"], []), call)
                    self.assertEqual(menu["fit_candidates"], [], call)
                    continue
                ranked += 1
                self.assertIn(walk["executed"], menu["fit_candidates"], call)
                for route in menu["fit_candidates"]:
                    self.assertTrue(route.startswith("rmma."), (call, route))
                    self.assertEqual(split(route), split(walk["executed"]), (call, route))
                self.assertNotEqual(answer["relative_abstain"], "profile", call)
                if answer["relative_abstain"] == "none":
                    self.assertIn(answer["executed"], menu["fit_candidates"], call)
                else:
                    self.assertEqual(answer["executed"], walk["executed"], call)
        self.assertGreater(ranked, 0, "the half-L2 rule answered no call of the grid")
        self.assertGreater(kept, 0, "no call of the grid was left to the prefill profile")
        narrow = self.query([dict(base, tokens=16, relative=True)])[0]
        if narrow["fit_tokens"] >= 16:
            self.ranked(narrow)

    def test_opt_in_and_row_isolation(self):
        base = projection(self.pci)
        trial = dict(base, relative=True)
        other = next(pci for pci in BOARDS.values() if pci != self.pci)
        default, first, foreign, off, again, last = self.query(
            [base, trial, dict(trial, pci_id=other), dict(base, relative=False), trial, base])
        self.assertEqual(default["route_policy"], "evidence")
        for key in ("shortlist", "relative_scores", "relative_inputs"):
            self.assertNotIn(key, default)
        self.assertEqual(default, off)
        self.assertEqual(default, last)
        self.ranked(first)
        self.assertEqual(foreign["shortlist"], [])
        self.assertEqual(first, again)
        self.assertEqual(first, self.query([trial])[0])

    def test_anonymous_cache(self):
        arch = next(cc for cc, pci in BOARDS.items() if pci == self.pci)
        query = dict(cc=arch, sms=60, format="q4k", n=4096, k=4096, tokens=4, relative=True,
                     driver=dict(sm_clock_khz=2400000, memory_clock_khz=10000000,
                                 memory_bus_bits=192))
        estimated, given = self.query(
            [query, dict(query, driver=dict(query["driver"], l2_bytes=32 * 1048576))])
        if not estimated["fit_carried"]:
            # An architecture of one raced board carries its fit to no other board.
            self.assertEqual(self.fitted, 75)
            for answer in (estimated, given):
                self.assertEqual((answer["relative_abstain"], answer["shortlist"]), ("board", []))
            return
        self.ranked(estimated, diagnostic=True)
        self.ranked(given, diagnostic=True)
        self.assertTrue(estimated["relative_l2_imputed"])
        self.assertNotIn("relative_l2_imputed", given)

    def test_eligible_families(self):
        # Every width the fit's races hold is served: the scope is the fit's, not this test's.
        widest = self.query([projection(self.pci, relative=True)])[0]["fit_tokens"]
        widths = [t for t in (1, 4, 5, 8, 9, 16, 17, 24, 32) if t <= widest]
        self.assertGreaterEqual(len(widths), 6)
        requests = [projection(self.pci, relative=True, tokens=t, policy=policy)
                    for policy in ("a8", "a16") for t in widths]
        for row, answer in zip(requests, self.query(requests)):
            with self.subTest(tokens=row["tokens"], policy=row["policy"]):
                names = self.ranked(answer)
                t = row["tokens"]
                a8 = row["policy"] == "a8"
                self.assertTrue(any(r.startswith("rmma.") for r in names))
                self.assertEqual("ggml_mmq" in names, a8 and t >= 5)
                self.assertEqual(any(r.startswith("ggml_vec") for r in names), a8 and t <= 8)
                self.assertEqual(any(r.startswith("r8.") for r in names), a8 and t <= 8)
                self.assertEqual(any(r.startswith("w4a8") for r in names), a8 and t >= 17)
                if self.pci != BOARDS[120]:
                    self.assertFalse(any(".c" in r for r in names))
        # MMQ requires whole 128-row tiles. Use a slice of a larger parent.
        partial, = self.query([projection(self.pci, relative=True, n=4032, parent_rows=8192,
                                          tokens=24, epilogue="swiglu")])
        self.assertNotIn("ggml_mmq", self.ranked(partial))

    def test_fallback_keeps_the_evidence_walk(self):
        # Each abstention names its one reason, and the answer is Evidence's to the field.
        # The fit states its own scope (fit_tokens): one call past a format's widest race, and
        # every format its races do not hold.
        formats = [dict(format="q2k"), dict(format="nvfp4", policy="a16"),
                   dict(format="fp8b128", policy="a16")]
        held = [a["fit_tokens"] for a in self.query(
            [projection(self.pci, relative=True, **f) for f in [{}, *formats]])]
        # A round of several sequences abstains where the walk runs the matrix kernel of the
        # measured verify band; where another authority of the walk answers ahead of that
        # rule there is no boundary to keep, and the board has no such case.
        band = [dict(format=form, n=n, k=k, tokens=tokens, lanes=4)
                for form in ("iq4xs", "iq3s") for n, k in ((6144, 5120), (17408, 5120))
                for tokens in (12, 16)]
        kept = [options for options, answer in zip(band, self.query(
                    [projection(self.pci, relative=True, **options) for options in band]))
                if answer["relative_abstain"] == "lanes"]
        for options in kept:
            self.assertEqual(self.query([projection(self.pci, **options)])[0]["executed"],
                             "ggml_mmq", options)
        cases = [(dict(prefill=True), "profile"), (dict(tokens=held[0] + 1), "width"),
                 *((f, "format") for f, tokens in zip(formats, held[1:]) if not tokens),
                 *((options, "lanes") for options in kept[:1])]
        self.assertGreater(held[0], 0)
        for options, reason in cases:
            with self.subTest(**options):
                base = projection(self.pci, **options)
                release, relative = self.query([base, dict(base, relative=True)])
                self.assertEqual(relative.pop("relative_fit"), "active")
                self.assertIsInstance(relative.pop("relative_fit_raced"), bool)
                relative.pop("fit_tokens")
                self.assertEqual(len(relative.pop("relative_board")), 6)
                relative.pop("fit_board")
                relative.pop("fit_carried")
                relative.pop("fit_margin")
                self.assertEqual(relative.pop("relative_abstain"), reason)
                self.assertEqual(relative.pop("shortlist"), [])
                self.assertEqual(relative.pop("relative_scores"), [])
                self.assertEqual(relative.pop("route_policy"), "relative")
                self.assertEqual(release.pop("route_policy"), "evidence")
                self.assertEqual(release, relative)
        # Under AllowA4, as the NVFP4 artifacts record it, a call is what AllowA8 makes of it but
        # where a kernel of 4-bit activations can take it: SM120, from 17 tokens.
        for tokens in (1, 6, 16, 17):
            a4, a8 = self.query([projection(self.pci, relative=True, format="nvfp4", policy=policy,
                                            tokens=tokens) for policy in ("a4", "a8")])
            with self.subTest(policy="a4", tokens=tokens):
                if self.fitted == 120 and tokens > 16:
                    self.assertEqual((a4["relative_abstain"], a4["shortlist"]), ("call", []))
                else:
                    for key in ("relative_abstain", "shortlist", "relative_scores", "executed"):
                        self.assertEqual(a4[key], a8[key])
        single, concurrent = self.query([
            projection(self.pci, relative=True, format="iq4xs", tokens=12, lanes=1),
            projection(self.pci, relative=True, tokens=4, lanes=4)])
        self.ranked(single)
        self.ranked(concurrent)

    def test_cluster_work_and_per_cta_depth(self):
        names = ["rmma.m1.n1.w1x8", "rmma.m1.n1.w1x8.c2", "rmma.m1.n1.w1x8.c8"]
        query = projection(self.pci, n=2048, lanes=4, relative=True, features_for=names,
                           shortlist_candidates=True)
        result, = self.query([query])
        vectors = result["relative_inputs"]
        base = vectors[0]
        # Their places in relative_score.cpp's inputs.
        depth, waves, cluster, cluster_waves, shared = 25, 28, 46, 47, 49
        self.assertEqual(base[cluster], 1)
        self.assertEqual(base[shared], 0)
        for width, name, vector in zip((2, 8), names[1:], vectors[1:]):
            if name not in result["shortlist_candidates"]:
                self.assertNotIn(name, result["shortlist"])
                continue
            self.assertIn(name, result["shortlist"])
            self.assertEqual(vector[cluster], width)
            self.assertEqual(vector[depth] * width, base[depth])
            self.assertAlmostEqual(vector[waves], base[waves] * width)
            self.assertEqual(vector[cluster_waves], base[cluster_waves])
            self.assertGreater(vector[shared], 0)

    def test_workspace_filters_without_rescoring(self):
        for tokens in (4, 24):
            base = projection(self.pci, relative=True, tokens=tokens)
            full, *limited, again = self.query(
                [base, *(dict(base, workspace_bytes=n) for n in (None, 0, 1)), base])
            self.assertEqual(full, again)
            self.ranked(full)
            # The register MMA and the BF16 tile read the caller's activation in place.
            expected = [(r, s) for r, s in zip(full["shortlist"], full["relative_scores"])
                        if r.startswith(("rmma.", "tiled."))]
            self.assertTrue(0 < len(expected) < len(full["shortlist"]))
            for answer in limited:
                self.assertEqual(list(zip(answer["shortlist"], answer["relative_scores"])),
                                 expected)
                self.assertEqual(answer["workspace_required"], 0)
                if answer["demotion"] != "none":
                    self.assertNotIn(answer["asked"], answer["shortlist"])

    def test_training_menu_uses_unscored_admission(self):
        cases = [projection(self.pci, relative=True, tokens=t, features_for=[TILE], **options)
                 for t in (1, 4, 8, 17, 24) for options in ({}, {"workspace_bytes": 0})]
        for q, reply in zip(cases, self.query([dict(q, fit_candidates=True) for q in cases])):
            with self.subTest(query=q):
                self.assertEqual(reply["fit_arch"], next(k for k, v in BOARDS.items()
                                                         if v == self.pci))
                self.assertRegex(reply["fit_kernel_sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(reply["fit_candidates"])
                # The ring tile is raced for the next fit and ranked by none. It needs a workspace
                # and an sm_80 board, and only the schedule of its rule is in the menu.
                rings = [r for r in reply["fit_candidates"] if r.startswith("ring")]
                if "workspace_bytes" in q or reply["fit_arch"] < 80:
                    self.assertEqual(rings, [])
                else:
                    self.assertIn(rings, (["ring"], ["ring.rows"]))
                self.assertCountEqual(reply["fit_undescribed"], rings)
                self.assertCountEqual([r for r in reply["fit_candidates"] if r not in rings],
                                      reply["shortlist"])
        self.query([dict(projection(self.pci), fit_candidates=True)], status=2)

    def test_features_are_independent_ordered_and_nullable(self):
        names = ["ggml_vec", TILE, "scalar", "ggml_vec"]
        base = projection(self.pci)
        plain, features, combined, unfitted, unsupported, empty = self.query([
            base, dict(base, features_for=names), dict(base, relative=True, features_for=names),
            dict(base, format="q2k", relative=True, features_for=names),
            dict(base, format="nvfp4", policy="a16", relative=True, features_for=names),
            dict(base, features_for=[])])
        vectors = features.pop("relative_inputs")
        # Beside each row its route's kernel family, whether or not the inputs describe it.
        families = features.pop("relative_families")
        self.assertEqual(features, plain)
        self.ranked(combined)
        self.assertEqual(combined["relative_inputs"], vectors)
        self.assertEqual(combined["relative_families"], families)
        self.assertEqual(len(families), len(names))
        self.assertEqual(families[0], families[3])
        self.assertEqual(len(set(families)), 3)
        self.assertEqual(len(vectors), len(names))
        self.assertEqual(vectors[0], vectors[3])
        self.assertNotEqual(vectors[0], vectors[1])
        for vector in vectors[:2]:
            self.assertEqual(len(vector), 63)
            self.assertTrue(all(map(finite, vector)))
        self.assertIsNone(vectors[2])
        # A format is described whether or not the fit holds it, so its races can be collected.
        # Outside the fit it is never scored. A vector grants no launch: admission is the
        # menu's half.
        for reply in (unfitted, unsupported):
            self.assertEqual([v is None for v in reply["relative_inputs"]],
                             [False, False, True, False])
            if not reply["fit_tokens"]:
                self.assertEqual(reply["shortlist"], [])
                self.assertEqual(reply["relative_abstain"], "format")
        self.assertEqual(empty["relative_inputs"], [])
        self.assertEqual(empty["relative_families"], [])

    def test_invalid_rows_do_not_leak_policy(self):
        base = projection(self.pci)
        bad = [dict(base, relative=x) for x in (0, 1, None, "true", [])]
        bad += [dict(base, relative=True, features_for=x) for x in
                (None, TILE, [3], [""], [TILE, "bogus"], ["x" * 65], [TILE] * 257)]
        bad += [dict(base, relative=True, lanes=5), dict(base, relative=True, parent_rows=1),
                dict(base, relative=True, decode_route="r8"),
                dict(pci_id=self.pci, relative=True, work=[dict(dram_bytes=128)])]
        *errors, after = self.query([*bad, base], status=2)
        for request, answer in zip(bad, errors):
            self.assertTrue(answer.get("error"), request)
        self.assertEqual(after, self.query([base])[0])


class RelativeBoards(unittest.TestCase):
    """The fit ranks the boards it raced, and another only where a held-out board carried."""
    # Reference boards of each architecture: the first of a row has races in every fit.
    BOARDS = (0x1E07, 0x1E84, 0x1E87, 0x2204, 0x2206, 0x2484, 0x2782, 0x2805, 0x2704,
              0x2B85, 0x2C02, 0x2F04)

    def test_a_board_without_races_is_ranked_only_at_a_carried_width(self):
        if not RelativeSelector.binary:
            self.skipTest("requires ninferno_route_analyzer_host")
        calls = [projection(pci, tokens=tokens) for pci in self.BOARDS for tokens in (4, 12, 24)]
        walks = RelativeSelector.query(calls)
        answers = RelativeSelector.query(
            [dict(call, relative=True, features_for=[TILE]) for call in calls])
        raced = others = 0
        for call, walk, answer in zip(calls, walks, answers):
            # A board of another architecture than the build's has no inputs and no say here.
            if answer["relative_inputs"][0] is None or answer["relative_fit"] != "active":
                continue
            self.assertEqual(answer["facts"], "verified", call)
            raced += answer["fit_board"]
            others += not answer["fit_board"]
            if answer["fit_board"] or answer["fit_carried"]:
                self.assertNotEqual(answer["relative_abstain"], "board", call)
            else:
                self.assertEqual(answer["relative_abstain"], "board", call)
                self.assertEqual((answer["shortlist"], answer["relative_scores"]), ([], []), call)
                self.assertEqual((answer["executed"], answer["authority"]),
                                 (walk["executed"], walk["authority"]), call)
        if raced + others:
            self.assertGreater(raced, 0, "the fit holds no reference board of its architecture")
            self.assertGreater(others, 0, "every reference board of the architecture has races")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("arch", nargs="?", help="numeric CUDA build architecture, e.g. 89 or 120a")
    args = parser.parse_args()
    RelativeSelector.binary = args.binary
    if args.arch is not None:
        match = re.fullmatch(r"(\d+)[af]?", args.arch)
        if not match:
            parser.error("invalid CUDA build architecture")
        RelativeSelector.arch = int(match[1])
    unittest.main(argv=[sys.argv[0]])
