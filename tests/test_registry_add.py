"""tools/spec/registry_add.py: the "*" fallback it writes and the load table warnings (no GPU).

    python3 tests/test_registry_add.py
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import struct
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "spec"))
import registry_add  # noqa: E402
import round_facts  # noqa: E402


def choice(config: str, drafter: str = "assistant") -> dict:
    return {"config": config, "drafter": drafter, "floor_tokens_per_round": 1.5}


def published(default: str, portable: str | None = None, **extra) -> dict:
    out = {"gpu_class": "gb203", "gpu": "RTX 5080", "applies_to": ["org/model"], "measured_on": "t",
           "default": choice(default), "non_thinking": choice(default), "thinking": choice(default)}
    if portable:
        out["portable"] = {"default": choice(portable), "non_thinking": choice(portable),
                           "thinking": choice(portable)}
    out.update(extra)
    return out


STAR_LOAD = [{"lanes": 2, "depth": 3}, {"lanes": 5, "depth": 0}]


def registry(*profiles: dict) -> dict:
    return {"models": [{"id": "m", "drafters": [{"name": "assistant"}], "profiles": list(profiles)}]}


class RegistryAdd(unittest.TestCase):
    def run_main(self, reg: dict, pub: dict, *flags: str) -> tuple[dict, str]:
        with tempfile.TemporaryDirectory() as tmp:
            reg_path, pub_path = Path(tmp) / "registry.json", Path(tmp) / "pub.json"
            reg_path.write_text(json.dumps(reg), encoding="utf-8")
            pub_path.write_text(json.dumps(pub), encoding="utf-8")
            err = io.StringIO()
            argv = sys.argv
            sys.argv = ["registry_add.py", "m", str(pub_path), "--registry", str(reg_path), *flags]
            try:
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    registry_add.main()
            finally:
                sys.argv = argv
            return json.loads(reg_path.read_text(encoding="utf-8")), err.getvalue()

    @staticmethod
    def star(reg: dict) -> dict:
        return next(p for p in reg["models"][0]["profiles"] if p["gpu_class"] == "*")

    def test_fallback_takes_portable_choices_and_load_marks(self):
        star = registry_add.fallback_of(published("mtp:6", "mtp:3", load=STAR_LOAD, load_partial=True,
                                                  load_measured_on="cells"))
        self.assertEqual(star["default"]["config"], "mtp:3")
        self.assertEqual(star["load_measured_on"], "fallback for unmeasured GPUs: RTX 5080 (gb203), cells")
        self.assertEqual(star["thinking"]["config"], "mtp:3")
        self.assertEqual(star["load"], STAR_LOAD)
        self.assertTrue(star["load_partial"])
        self.assertNotIn("served", star)

    def test_fallback_carries_the_gain(self):
        source = published("mtp:6", "mtp:3")
        gains = {"acceptance": 0.5, "plain_tok_s": 100.0, "speedup": 1.7, "tok_s": 170.0, "tokens_per_round": 2.5}
        source["portable"]["default"].update(gains)
        choice = registry_add.fallback_of(source)["default"]
        self.assertEqual({k: choice.get(k) for k in gains}, gains)

    def test_retune_keeps_the_profile_in_its_place(self):
        first = published("mtp:6")
        other = dict(published("mtp:6"), gpu_class="ad102", applies_to=["org/other"])
        reg, _ = self.run_main(registry(first, other), published("mtp:4"))
        profiles = reg["models"][0]["profiles"]
        self.assertEqual([p["gpu_class"] for p in profiles], ["gb203", "ad102"])
        self.assertEqual(profiles[0]["default"]["config"], "mtp:4")

    def test_profiles_name_their_quantization(self):
        # #1508: a profile names the quantization it was measured on (--quant, else its
        # measured_on's "REPO --quant LABEL"); a tune of another quantization of the same class,
        # applies_to and requires is kept beside it, one of the same is replaced.
        hub = lambda q, config: published(config, measured_on=f"org/model-GGUF --quant {q} --with-drafters "
                                                              "artifact, RTX 5080, built-in corpus")
        self.assertEqual(registry_add.quant_of(hub("UD-Q4_K_XL", "mtp:5")), "UD-Q4_K_XL")
        self.assertEqual(registry_add.quant_of(published("mtp:5", measured_on="x.ninferno, RTX 5080")), "")
        reg, _ = self.run_main(registry(), hub("UD-Q4_K_XL", "mtp:5"))
        reg, _ = self.run_main(reg, hub("UD-IQ2_XXS", "mtp:3"))
        reg, _ = self.run_main(reg, hub("UD-Q4_K_XL", "mtp:4"))
        profiles = reg["models"][0]["profiles"]
        self.assertEqual([(p["quant"], p["default"]["config"]) for p in profiles],
                         [("UD-Q4_K_XL", "mtp:4"), ("UD-IQ2_XXS", "mtp:3")])
        reg, _ = self.run_main(reg, published("mtp:2"), "--quant", "Q8_0")
        self.assertEqual(reg["models"][0]["profiles"][-1]["quant"], "Q8_0")

    def test_profiles_name_the_repository_measured(self):
        # #1508 review: the measured repository and quantization are read from a hub start
        # ("org/name --quant LABEL", "org/name LABEL") or a file name ("X-UD-Q4_K_XL.ninferno"),
        # never from units ("tok/s", "892g/893g"), branches ("feat/x") nor a KV codec ("BF16 KV").
        of = lambda on: registry_add.measured_of(published("mtp:5", measured_on=on))
        self.assertEqual(of("org/X-GGUF --quant UD-Q4_K_XL --with-drafters artifact"), ("org/X-GGUF", "UD-Q4_K_XL"))
        self.assertEqual(of("muse (org/X-GGUF UD-Q4_K_XL --with-drafters)"), ("org/X-GGUF", "UD-Q4_K_XL"))
        self.assertEqual(of("X-UD-Q4_K_XL-dflash2.ninferno, 12 tok/s, 892g/893g"), ("", "UD-Q4_K_XL"))
        self.assertEqual(of("X-IQ3_XXS.gguf + d-Q4_K_M, BF16 KV"), ("", "IQ3_XXS"))
        self.assertEqual(of("X UD-IQ3_XXS GGUF, BF16 KV, at feat/x-head e302c9f3b"), ("", "UD-IQ3_XXS"))
        self.assertEqual(of("x_q4_0.ninferno + mtp_Q4_0.ninferno"), ("", ""))

    def test_retune_replaces_a_profile_that_names_no_quantization(self):
        # A profile published before quantizations were named is replaced by its re-tune, not
        # kept beside it (the same class, applies_to and requires).
        old = published("mtp:6", measured_on="x.ninferno, RTX 5080")
        reg, _ = self.run_main(registry(old), published(
            "mtp:4", measured_on="org/X-GGUF --quant UD-Q4_K_XL --with-drafters artifact"))
        profiles = reg["models"][0]["profiles"]
        self.assertEqual([(p.get("quant"), p.get("measured_repo"), p["default"]["config"]) for p in profiles],
                         [("UD-Q4_K_XL", "org/X-GGUF", "mtp:4")])

    def test_backfill_quant_keeps_the_measurement_date(self):
        old = dict(published("mtp:5", measured_on="org/model-GGUF --quant Q4_K_M --with-drafters artifact"),
                   measured_at="2026-12-01", quant="Q4_0")
        star = dict(published("mtp:5", measured_on="fallback for unmeasured GPUs: org/model-GGUF --quant Q4_K_M"),
                    gpu_class="*", measured_at="2026-12-01")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            path.write_text(json.dumps(dict(registry(old, star), version=3)), encoding="utf-8")
            argv = sys.argv
            sys.argv = ["registry_add.py", "--backfill-quant", "--registry", str(path)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    registry_add.main()
            finally:
                sys.argv = argv
            reg = json.loads(path.read_text(encoding="utf-8"))
        first, fallback = reg["models"][0]["profiles"]
        self.assertEqual(first["quant"], "Q4_K_M")  # a name read wrongly before is corrected
        self.assertEqual(first["measured_repo"], "org/model-GGUF")
        self.assertEqual(first["measured_at"], "2026-12-01")
        self.assertNotIn("quant", fallback)
        self.assertEqual(reg["version"], 4)

    def test_fallback_keeps_the_old_star_load_of_the_same_kind(self):
        old_star = {"gpu_class": "*", "applies_to": [], "default": choice("mtp:7"), "load": STAR_LOAD,
                    "load_measured_on": "5090", "load_partial": True}
        reg, err = self.run_main(registry(old_star), published("mtp:6", "mtp:3"), "--fallback")
        star = self.star(reg)
        self.assertEqual(star["default"]["config"], "mtp:3")
        self.assertEqual(star["load"], STAR_LOAD)
        self.assertEqual(star["load_measured_on"], "5090")
        self.assertTrue(star["load_partial"])

    def test_fallback_drops_an_old_star_load_of_another_kind(self):
        old_star = {"gpu_class": "*", "applies_to": [], "default": choice("dflash:7", "dflash"),
                    "load": STAR_LOAD}
        reg = registry(old_star)
        reg["models"][0]["drafters"].append({"name": "dflash"})
        reg, err = self.run_main(reg, published("mtp:6", "mtp:3"), "--fallback")
        self.assertNotIn("load", self.star(reg))
        self.assertIn("dropped", err)

    def test_undeclared_drafter_in_portable_choices_is_refused(self):
        pub = published("mtp:6", "mtp:3")
        pub["portable"]["thinking"] = choice("dflash:7", "dflash")
        with self.assertRaises(SystemExit):
            self.run_main(registry(), pub, "--fallback")

    def test_load_table_draft_widths(self):
        registry_add.check_load([{"lanes": 2, "depth": 3, "draft_width": "block"},
                                 {"lanes": 4, "depth": 2, "draft_width": "drafts"}, {"lanes": 6, "depth": 0}])
        for bad in ({"lanes": 2, "depth": 0, "draft_width": "block"},
                    {"lanes": 2, "depth": 3, "draft_width": "wide"}):
            with self.assertRaises(SystemExit):
                registry_add.check_load([bad])

    def test_retune_keeps_the_load_marks(self):
        old = dict(published("mtp:6"), load=STAR_LOAD, load_partial=True)
        reg, _ = self.run_main(registry(old), published("mtp:5"))
        (kept,) = [p for p in reg["models"][0]["profiles"] if p["gpu_class"] == "gb203"]
        self.assertEqual(kept["default"]["config"], "mtp:5")
        self.assertEqual(kept["load"], STAR_LOAD)
        self.assertTrue(kept["load_partial"])

    def test_retune_drops_a_load_table_of_another_kind(self):
        old = dict(published("mtp:6"), load=STAR_LOAD)
        reg = registry(old)
        reg["models"][0]["drafters"].append({"name": "dflash2"})
        pub = published("dflash2:7")
        for key in ("default", "non_thinking", "thinking"):
            pub[key]["drafter"] = "dflash2"
        reg, err = self.run_main(reg, pub, "--fallback")
        (new,) = [p for p in reg["models"][0]["profiles"] if p["gpu_class"] == "gb203"]
        self.assertNotIn("load", new)
        self.assertNotIn("load", self.star(reg))
        self.assertIn("dropped", err)

    def test_variant_profile_requires_its_drafter_beside_the_published_one(self):
        reg = registry(published("mtp:3"))
        reg["models"][0]["drafters"][0]["variants"] = ["q8"]
        pub = published("mtp:8")
        for key in ("default", "non_thinking", "thinking"):
            pub[key]["drafter"] = "assistant.q8"
        reg, _ = self.run_main(reg, pub)
        profiles = reg["models"][0]["profiles"]
        self.assertEqual([(p.get("requires"), p["default"]["config"]) for p in profiles],
                         [(None, "mtp:3"), (["assistant.q8"], "mtp:8")])

    def test_undeclared_variant_refused(self):
        pub = published("mtp:8")
        pub["default"]["drafter"] = "assistant.nvfp4"
        with self.assertRaises(SystemExit):
            self.run_main(registry(), pub)

    @staticmethod
    def load_file(gpu_class: str = "gv100") -> dict:
        return {"gpu_class": gpu_class, "gpu": "Quadro GV100", "applies_to": [], "load_partial": False,
                "load": [{"lanes": 2, "depth": 1}, {"lanes": 3, "depth": 0}], "load_measured_on": "cells"}

    def test_load_lands_on_its_quantization_only(self):
        # Codex on #1510: profiles of one class and requires that differ by quantization each take
        # only a table measured on theirs; a class with no profile of it, the one naming none.
        xl = dict(published("dflash2:7"), gpu_class="gv100", quant="UD-Q4_K_XL")
        iq = dict(published("mtp:3"), gpu_class="gv100", quant="UD-IQ3_XXS")
        old = dict(published("mtp:4"), gpu_class="gv100")
        load = dict(self.load_file(), load_measured_on="org/X-GGUF --quant UD-IQ3_XXS, cells")
        reg, _ = self.run_main(registry(xl, iq, old), load, "--load")
        tables = [(p.get("quant"), "load" in p) for p in reg["models"][0]["profiles"]]
        self.assertEqual(tables, [("UD-Q4_K_XL", False), ("UD-IQ3_XXS", True), (None, False)])
        reg, _ = self.run_main(registry(xl, iq, old), self.load_file(), "--load", "--quant", "Q8_0")
        tables = [(p.get("quant"), "load" in p) for p in reg["models"][0]["profiles"]]
        self.assertEqual(tables, [("UD-Q4_K_XL", False), ("UD-IQ3_XXS", False), (None, True)])
        with self.assertRaises(SystemExit):  # neither its quantization nor one naming none
            self.run_main(registry(xl, iq), self.load_file(), "--load", "--quant", "Q8_0")
        # Another repository's measurement of the same label never takes it.
        other = dict(iq, measured_repo="org/Other-GGUF")
        mine = dict(published("mtp:2"), gpu_class="gv100", quant="UD-IQ3_XXS", measured_repo="org/X-GGUF")
        reg, _ = self.run_main(registry(other, mine), load, "--load")
        tables = [(p.get("measured_repo"), "load" in p) for p in reg["models"][0]["profiles"]]
        self.assertEqual(tables, [("org/Other-GGUF", False), ("org/X-GGUF", True)])

    def test_create_names_no_measurement(self):
        # A profile made from another's choices (--create) measured nothing itself: no quant,
        # no measured_repo, though the load file names them.
        star = {"gpu_class": "*", "applies_to": [], "measured_on": "5090", "default": choice("mtp:3")}
        load = dict(self.load_file(), load_measured_on="org/X-GGUF --quant UD-IQ3_XXS, cells")
        reg, _ = self.run_main(registry(star), load, "--load", "--create")
        (made,) = [p for p in reg["models"][0]["profiles"] if p["gpu_class"] == "gv100"]
        self.assertNotIn("quant", made)
        self.assertNotIn("measured_repo", made)
        self.assertEqual(made["load"], self.load_file()["load"])

    def test_create_takes_the_star_choices(self):
        star = {"gpu_class": "*", "applies_to": [], "measured_on": "5090", "default": choice("mtp:3")}
        reg, _ = self.run_main(registry(star), self.load_file(), "--load", "--create")
        (made,) = [p for p in reg["models"][0]["profiles"] if p["gpu_class"] == "gv100"]
        self.assertEqual(made["default"], choice("mtp:3"))
        self.assertEqual(made["load"], self.load_file()["load"])
        self.assertEqual(made["measured_on"],
                         "choices: the * fallback's, without its speeds (5090); load measured here")
        self.assertEqual(made["floors_from"], "the * fallback")

    def test_create_from_a_class_takes_its_choices_without_speeds(self):
        # A model with no "*" profile (Nemotron 3.5): the class that served the GPU (ga102) gives its
        # published choices, stripped to configuration, drafter and floor; the repository-specific
        # profile only when no other.
        ga102 = dict(published("mtp:2", "mtp:3"), gpu_class="ga102", gpu="RTX 3090", applies_to=[],
                     source="spec-tune x")
        for key in ("default", "non_thinking", "thinking"):
            ga102[key] = dict(ga102[key], tok_s=300.0, plain_tok_s=200.0, speedup=1.5, acceptance=0.7)
        ga102_repo = dict(published("mtp:5"), gpu_class="ga102", gpu="RTX 3090")
        with self.assertRaises(SystemExit):  # no "*" profile to take them from
            self.run_main(registry(ga102_repo, ga102), self.load_file(), "--load", "--create")
        reg, _ = self.run_main(registry(ga102_repo, ga102), self.load_file(), "--load",
                               "--create-from", "ga102")
        (made,) = [p for p in reg["models"][0]["profiles"] if p["gpu_class"] == "gv100"]
        for key in ("default", "non_thinking", "thinking"):
            self.assertEqual(made[key], choice("mtp:2"))  # no tok_s, plain_tok_s, speedup, acceptance
        self.assertNotIn("portable", made)
        self.assertEqual((made["gpu"], made["applies_to"], made["source"]),
                         ("Quadro GV100", [], "spec-tune x"))
        self.assertEqual(made["measured_on"], "choices: the ga102 profile (RTX 3090)'s, without its "
                                              "speeds (t); load measured here")
        self.assertEqual(made["floors_from"], "the ga102 profile (RTX 3090)")
        self.assertEqual(made["load"], self.load_file()["load"])
        # The template keeps its own profile; a class that has a profile is not created again.
        self.assertEqual(sum(p["gpu_class"] == "ga102" for p in reg["models"][0]["profiles"]), 2)
        with self.assertRaises(SystemExit):  # no template of these requires
            self.run_main(registry(ga102), self.load_file(), "--load", "--create-from", "ga102",
                          "--requires", "mtp")

    def test_create_from_a_pair(self):
        # A class a registry pair serves (Qwen3.8-27B's sibling on the RTX 5070 Ti, Qwen3.5-9B's own
        # GV100 tune): the pair's tune gives the choices, stripped alike.
        tune = {"created": "2026-10-25T00:00:00Z", "settings": "s", "key": {"gpu": "gb203:70sm"},
                "default": dict(choice("mtp:3"), tok_s=120.0), "thinking": dict(choice("mtp:5"), tok_s=1.0),
                "non_thinking": dict(choice("mtp:3"), speedup=2.0)}
        reg = registry()
        reg["pairs"] = [{"target_repo": "org/m-GGUF@abc Q4", "tune": tune},
                        {"target_repo": "org/m-GGUF@abc Q4", "tune": dict(tune, key={"gpu": "ad102:128sm"})}]
        reg, _ = self.run_main(reg, self.load_file(), "--load", "--requires", "mtp", "--create-from",
                               "pair:gb203:70sm", "--target", "org/m-GGUF@abc", "--quant", "Q4")
        (made,) = [p for p in reg["models"][0]["profiles"] if p["gpu_class"] == "gv100"]
        self.assertEqual((made["default"], made["thinking"], made["non_thinking"]),
                         (choice("mtp:3"), choice("mtp:5"), choice("mtp:3")))
        self.assertEqual(made["requires"], ["mtp"])
        self.assertEqual(made["floors_from"], "the registry pair org/m-GGUF@abc Q4 on gb203:70sm")
        self.assertEqual(made["load"], self.load_file()["load"])
        with self.assertRaises(SystemExit):  # no such pair
            self.run_main(reg, self.load_file(), "--load", "--create-from", "pair:tu102:68sm",
                          "--target", "org/m-GGUF@abc", "--quant", "Q4")


class Stamps(unittest.TestCase):
    def test_a_changed_profile_is_dated_and_the_version_bumped(self):
        reg = {"schema": 1, "version": 3, "published": "2026-01-01",
               "models": [{"id": "m", "profiles": [published("mtp:6"), published("mtp:4", gpu_class="gb202")]}]}
        registry_add.stamp_registry(reg, None, "2026-02-02")
        self.assertEqual(reg["version"], 3)
        kept = json.loads(json.dumps(reg))
        reg["models"][0]["profiles"][1]["default"]["config"] = "mtp:5"
        self.assertTrue(registry_add.stamp_registry(reg, kept, "2026-03-03"))
        first, second = reg["models"][0]["profiles"]
        self.assertEqual((reg["version"], reg["published"]), (4, "2026-03-03"))
        self.assertEqual(first["measured_at"], "2026-02-02")
        self.assertEqual(first["revision"], kept["models"][0]["profiles"][0]["revision"])
        self.assertEqual(second["measured_at"], "2026-03-03")
        self.assertNotEqual(second["revision"], kept["models"][0]["profiles"][1]["revision"])
        self.assertEqual(list(second)[-1], "revision")
        self.assertEqual(list(second)[list(second).index("measured_on") + 1], "measured_at")
        again = json.loads(json.dumps(reg))
        self.assertFalse(registry_add.stamp_registry(reg, again, "2026-04-04"))
        self.assertEqual(reg, again)

    def test_the_compiled_in_registry_is_stamped(self):
        path = Path(__file__).resolve().parents[1] / "src/spec/data/drafter_registry.json"
        reg = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(reg.get("version", 0), 1)
        for m in reg["models"]:
            for p in m["profiles"]:
                self.assertEqual(p.get("revision"), registry_add.revision_of(p),
                                 f"{m['id']} {p['gpu_class']}: edited without the tool "
                                 "(python tools/spec/registry_add.py --restamp)")
                self.assertRegex(p.get("measured_at", ""), r"^\d{4}-\d{2}-\d{2}$")

    def test_the_compiled_in_registry_names_no_local_path(self):
        # The registry ships in the engine: a lab path (an artifact under the stand's cache, #999's
        # codex review) is meaningless elsewhere and leaks the lab's layout. pair_of drops them;
        # this holds for entries written any other way too.
        path = Path(__file__).resolve().parents[1] / "src/spec/data/drafter_registry.json"
        local = re.compile(r"^(/|~|[A-Za-z]:[\\/])|/\.cache/|huggingface/hub")

        def strings(node, where):
            if isinstance(node, dict):
                for k, v in node.items():
                    yield from strings(v, f"{where}.{k}")
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    yield from strings(v, f"{where}[{i}]")
            elif isinstance(node, str):
                yield where, node

        found = [f"{w}: {v}" for w, v in strings(json.loads(path.read_text(encoding="utf-8")), "")
                 if local.search(v)]
        self.assertEqual(found, [])


class ShippedPairs(unittest.TestCase):
    """The shipped registry's pairs load in the engine (src/spec/pairs.cpp reads them typed)."""

    def test_no_null_pair_fields(self):
        # #1438: a pair written with "lab_board": null stopped every start with json type_error.302.
        path = Path(__file__).resolve().parents[1] / "src/spec/data/drafter_registry.json"
        for pair in json.loads(path.read_text(encoding="utf-8"))["pairs"]:
            nulls = [k for k, v in pair.items() if v is None]
            self.assertFalse(nulls, f"{pair.get('target_repo')}: null {nulls}")
            if "lab_board" in pair:
                self.assertRegex(pair["lab_board"], r"^0x[0-9A-Fa-f]{4}$", pair.get("target_repo"))


    def test_no_chain_yields_more_by_stopping(self):
        path = Path(__file__).resolve().parents[1] / "src/spec/data/drafter_registry.json"
        for pair in json.loads(path.read_text(encoding="utf-8"))["pairs"]:
            self.assertEqual(registry_add.impossible_chains(pair["tune"])[0], [],
                             f"{pair['target_repo']} on {pair.get('lab_board')}")


class PairTest(unittest.TestCase):
    """--pair: a lab measurement of one target and its drafters as the registry's pair."""

    def test_a_chain_that_yields_more_by_stopping_is_refused(self):
        def tune(whole: int, stopped: int) -> dict:
            cut = lambda floor, accepted, rounds: {"floor": floor, "accepted": accepted, "rounds": rounds}
            return {"measurements": [{"config": "mtp:5+head", "family": "prose", "tokens": 2050,
                                      "rounds": 1000}],
                    "chains": {"prose": [cut(0.2, whole, [100, 100, 100, 100, 600, 0, 0, 0, 0]),
                                         cut(0.5, stopped, [400, 200, 100, 100, 200, 0, 0, 0, 0])]}}

        self.assertEqual(registry_add.impossible_chains(tune(1050, 1100)), ([], []))  # the noise
        self.assertEqual([len(x) for x in registry_add.impossible_chains(tune(1050, 1310))], [1, 0])
        # Qwen4 35B on an RTX 5090: another text of the same seeds, 2.31 for 2.05, twice.
        easier = tune(1310, 1200)
        self.assertEqual([len(x) for x in registry_add.impossible_chains(easier)], [0, 1])
        with self.assertRaises(SystemExit):
            registry_add.pair_of({**self.tune, **tune(1050, 1310)}, {"engine": "e"}, "r", "q", ["0" * 64])

    tune = {"key": {"engine": "ninferno-spec-1", "gpu": "ad104:60sm"},
            "measurements": [{"config": "plain"}, {"config": "dflash:7"}]}
    manifest = {"target": {"engine": "qwen3_5"},
                "drafters": [{"kind": "mtp", "repo": None, "status": "embedded"},
                             {"kind": "dflash", "repo": "z-lab/Qwen3.5-9B-DFlash",
                              "revision": "5fc3b3d4", "status": "embedded"}]}

    def test_slowed_tune_cannot_enter_the_registry(self):
        for count in (1, 12):
            tune = dict(self.tune, settings=f"context 4096, {count} requests slowed by the board's heat")
            with self.assertRaisesRegex(SystemExit, "thermal slowdown"):
                registry_add.pair_of(tune, self.manifest, "org/m@abc", "Q4_K_M", ["a" * 64])
        clean = dict(self.tune, settings="context 4096, 0 requests slowed by the board's heat")
        registry_add.pair_of(clean, self.manifest, "org/m@abc", "Q4_K_M", ["a" * 64])

    def test_pair_of_a_tune(self):
        pair = registry_add.pair_of(self.tune, self.manifest, "org/m@abc", "UD-Q4_K_XL",
                                    ["B" * 64, "a" * 64])
        self.assertEqual(pair["target"], "a" * 64 + "," + "b" * 64)
        self.assertEqual(pair["generation"], "sm89")
        self.assertEqual(pair["target_bits"], 4)
        self.assertEqual(pair["engine"], "qwen3_5")
        self.assertEqual(pair["drafters"], {"dflash": "z-lab/Qwen3.5-9B-DFlash@5fc3b3d4"})
        self.assertEqual(pair["target_repo"], "org/m@abc UD-Q4_K_XL")

    def test_local_paths_are_dropped(self):
        tune = json.loads(json.dumps(self.tune))
        tune["artifact"] = "/root/x.ninferno"
        tune["drafters"] = [{"name": "a", "artifact": "/root/a.ninferno"}]
        pair = registry_add.pair_of(tune, self.manifest, "org/m@abc", "Q4_K_M", ["a" * 64])
        self.assertNotIn("artifact", pair["tune"])
        self.assertNotIn("artifact", pair["tune"]["drafters"][0])

    def test_labels_and_generations(self):
        self.assertEqual(registry_add.label_bits("TQ1_0"), 1)
        self.assertEqual(registry_add.label_bits("IQ2_M"), 2)
        self.assertEqual(registry_add.label_bits(""), 16)
        self.assertEqual(registry_add.generation_of("gb203:70sm"), "sm120")

    def test_a_tune_without_a_drafter_is_refused(self):
        bare = {"key": self.tune["key"], "measurements": [{"config": "plain"}]}
        with self.assertRaises(SystemExit):
            registry_add.pair_of(bare, self.manifest, "org/m@abc", "Q4_K_M", ["a" * 64])

    def test_bad_weights_are_refused(self):
        with self.assertRaises(SystemExit):
            registry_add.pair_of(self.tune, self.manifest, "org/m@abc", "Q4_K_M", ["abc"])

    def test_a_pair_replaces_its_own(self):
        pair = registry_add.pair_of(self.tune, self.manifest, "org/m@abc", "Q4_K_M", ["a" * 64])
        again = json.loads(json.dumps(pair))
        again["target_repo"] = "org/m@def Q4_K_M"
        other = json.loads(json.dumps(pair))
        other["tune"]["key"]["gpu"] = "ad102:128sm"
        pairs = registry_add.put_pair(registry_add.put_pair([pair], other), again)
        self.assertEqual(len(pairs), 2)
        self.assertIn("org/m@def Q4_K_M", [p["target_repo"] for p in pairs])


class OutdatedRecords(unittest.TestCase):
    """A tune of today's engine takes out another version's records of its model."""

    @staticmethod
    def pair(repo: str, modes: list[str], today: bool, gpu: str = "ad104:60sm") -> dict:
        engine = registry_add.spec_engine() if today else "ninferno-spec-0"
        return {"target": repo, "engine": "qwen3_5", "target_repo": repo,
                "tune": {"key": {"engine": engine, "gpu": gpu},
                         "measurements": [{"config": c} for c in ["plain"] + modes]}}

    def test_the_model_of_a_repository(self):
        for repo, model in {"unsloth/Qwen3.8-27B-GGUF@4ca72078 UD-IQ3_XXS": "qwen3.8-27b",
                            "nvidia/Qwen3.8-27B-NVFP4@1 bf16": "qwen3.8-27b",
                            "bartowski/Qwen_Qwen3.8-27B-GGUF@2 Q4_K_M": "qwen3.8-27b",
                            "unsloth/Qwen3.5-9B-MTP-GGUF@3 Q4_K_M": "qwen3.5-9b",
                            "cyankiwi/Qwen3.5-9B-AWQ-4bit@4 int4": "qwen3.5-9b",
                            "HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive@5 Q4_K_M":
                                "qwen3.5-9b-uncensored-hauhaucs-aggressive"}.items():
            self.assertEqual(registry_add.repo_model(repo), model, repo)

    def test_another_versions_records_of_the_model_go(self):
        old = self.pair("a/Qwen3.8-27B-GGUF@1 Q4_K_M", ["mtp:3"], False, "ga102:82sm")
        deeper = self.pair("a/Qwen3.8-27B-GGUF@1 Q4_K_M", ["mtp:3", "dflash2:7"], False, "ad102:128sm")
        other = self.pair("a/Qwen3.5-9B-GGUF@1 Q4_K_M", ["mtp:3"], False)
        new = self.pair("b/Qwen3.8-27B-NVFP4@1 bf16", ["mtp:2", "mtp:3"], True)
        self.assertEqual(registry_add.put_pair([old, deeper, other], new), [other, new])

    def test_an_outdated_tune_takes_nothing_out(self):
        old = self.pair("a/Qwen3.8-27B-GGUF@1 Q4_K_M", ["mtp:3"], False)
        late = self.pair("a/Qwen3.8-27B-GGUF@1 Q5_K_M", ["mtp:3"], False)
        self.assertEqual(registry_add.put_pair([old], late), [old, late])


class RoundFactsTest(unittest.TestCase):
    """tools/spec/round_facts.py: what each pass of a round reads, from a tensor table."""

    def test_the_sides_of_a_hyper_connection_mix(self):
        sides = {"blk.0.hc_attn_down_inject.weight": "down", "blk.3.hc_ffn_up.weight": "up",
                 "output_hc_down.weight": "down", "blk.41.nextn.hc_head_up.weight": "up",
                 "model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": "down",
                 "model.hyper_connection_mixer.input_mix_weight_up.weight": "up",
                 "blk.0.hc_attn_norm.weight": "", "blk.0.ffn_down.weight": "",
                 "model.layers.0.mlp.up_proj.weight": ""}
        self.assertEqual({name: round_facts.mix_part(name) for name in sides}, sides)

    @staticmethod
    def table(names: dict, meta: dict | None = None) -> dict:
        return {"meta": meta or {}, "tensors": {n: b for n, (b, e) in names.items()},
                "elems": {n: e for n, (b, e) in names.items()}}

    def pair(self, configs: list[str], drafters: dict | None = None, kinds: tuple = ()) -> dict:
        return {"target_repo": "org/t@1 Q4_K_M", "drafters": drafters or {},
                "tune": {"key": {"gpu": "ad104:60sm"}, "drafters": [{"kind": k} for k in kinds],
                         "measurements": [{"config": c} for c in configs + ["plain"]]}}

    def test_mtp_layers_and_dflash(self):
        meta = {"general.architecture": "qwen35", "qwen35.block_count": 3, "qwen35.nextn_predict_layers": 1}
        target = self.table({"token_embd.weight": (100, 400), "output.weight": (100, 400),
                             "blk.0.attn_q.weight": (50, 200), "blk.1.ffn_up.weight": (50, 200),
                             "blk.2.nextn.eh_proj.weight": (10, 40), "v.blk.0.w": (999, 999)}, meta)
        drafter = self.table({"model.layers.0.mlp.up_proj.weight": (30, 15)}, {"block_size": 16})
        tables = {"org/t@1 Q4_K_M": target, "drafter:z/d@2": drafter}
        facts = round_facts.round_facts(self.pair(["mtp:3", "dflash:7"], {"dflash": "z/d@2"}), tables, {})
        self.assertEqual(facts["target"], {"bytes": 200, "params": 800})
        self.assertEqual(facts["drafters"]["mtp"], {"bytes": 10, "params": 40, "rows": 1, "per_draft": True,
                                                    "head": {"bytes": 100, "params": 400}})
        block = {"bytes": 30, "params": 15, "rows": 0, "per_draft": False,
                 "head": {"bytes": 100, "params": 400}}
        self.assertEqual(facts["drafters"]["dflash"], block)  # the anchor and the k drafts
        # The dense family drafts the whole block for one request (spec/engine_support.h).
        dense = dict(self.pair(["dflash:7"], {"dflash": "z/d@2"}), engine="dense")
        facts = round_facts.round_facts(dense, tables, {})
        self.assertEqual(facts["drafters"]["dflash"], dict(block, rows=16))
        drafter["meta"] = {}
        self.assertIsNone(round_facts.round_facts(dense, tables, {}))  # no block_size: no DFlash facts

    def test_the_shared_expert_and_the_router_are_told_apart(self):
        # Same shapes, another time of the step: the shared expert runs beside the routed ones.
        def of(table: dict, model: str = "") -> dict:
            names = {n: (1, d[0] * d[1]) for n, (_, d) in table.items()}
            t = dict(self.table(names, {"general.architecture": model or "qwen35moe"}), shapes=table)
            return {(g["n"], g.get("moe")): g["count"] for g in round_facts.linears(t, ("body",))}

        gguf = {"blk.0.ffn_gate_inp.weight": ["gguf:F32", [2048, 256]],
                "blk.0.ffn_gate_shexp.weight": ["gguf:Q6_K", [2048, 512]],
                "blk.0.ffn_up_shexp.weight": ["gguf:Q6_K", [2048, 512]],
                "blk.0.attn_k.weight": ["gguf:Q6_K", [2048, 512]]}
        self.assertEqual(of(gguf), {(256, "router"): 1, (512, "shared"): 2, (512, None): 1})
        self.assertEqual(of(gguf, "nemochonk"), {(256, None): 1, (512, None): 3})
        part = round_facts.moe_part
        self.assertEqual(part("model.layers.0.mlp.gate.weight", {}), "router")
        self.assertEqual(part("backbone.layers.1.mixer.shared_experts.up_proj.weight", {}), "shared")
        self.assertEqual(part("model.layers.0.mlp.shared_expert.gate_proj.weight", {}), "shared")
        self.assertEqual(part("model.layers.0.mlp.gate_proj.weight", {}), "")

    def test_nemotron_sidecar_counts_its_nextn_layer(self):
        meta = {"general.architecture": "nemotron_h_moe", "nemotron_h_moe.expert_count": 8,
                "nemotron_h_moe.expert_used_count": 2}
        target = self.table({"output.weight": (10, 40), "blk.0.ffn_up_exps.weight": (80, 320),
                             "blk.0.attn_q.weight": (5, 20)}, meta)
        side = self.table({"output.weight": (10, 40), "blk.0.attn_q.weight": (3, 12),
                           "blk.0.ffn_up_exps.weight": (16, 64)},
                          dict(meta, **{"nemotron_h_moe.block_count": 1,
                                        "nemotron_h_moe.nextn_predict_layers": 1}))
        registry = {"models": [{"drafters": [{"kind": "nemotron_h_mtp", "repo": "b/g", "gguf": "mtp-Q4_0"}]}]}
        tables = {"org/t@1 Q4_K_M": target, "drafter:b/g@3:mtp-Q4_0.gguf": side}
        facts = round_facts.round_facts(self.pair(["mtp:2"], {"nemotron_h_mtp": "b/g@3"}, ("nemotron_h_mtp",)),
                                        tables, registry)
        # The head it carries is the target's, which the converter does not take from it.
        self.assertEqual(facts["drafters"]["mtp"], {"bytes": 3, "params": 12, "expert_bytes": 16,
                                                    "expert_params": 64, "experts": 8, "experts_used": 2,
                                                    "head": {"bytes": 10, "params": 40},
                                                    "rows": 1, "per_draft": True})

    def test_packed_safetensors_count_logical_parameters(self):
        header = {"a.qweight": {"dtype": "I32", "shape": [4, 2], "data_offsets": [0, 32]},
                  "a.scales": {"dtype": "F16", "shape": [2], "data_offsets": [32, 36]},
                  "b.weight_packed": {"dtype": "U8", "shape": [4], "data_offsets": [36, 40]},
                  "b.weight_scale": {"dtype": "F8_E4M3", "shape": [1], "data_offsets": [40, 41]},
                  "c.weight": {"dtype": "BF16", "shape": [3], "data_offsets": [41, 47]}}
        tensors, elems, shapes = round_facts.parse_safetensors_header(header, 4)
        self.assertEqual(elems, {"a.qweight": 64, "a.scales": 0, "b.weight_packed": 8, "b.weight_scale": 0,
                                 "c.weight": 3})
        self.assertEqual(tensors["a.scales"], 4)
        self.assertEqual(shapes["a.qweight"], ["int4", [4, 2]])
        self.assertEqual(shapes["b.weight_packed"], ["nvfp4", [4]])
        self.assertEqual(shapes["b.weight_scale"], ["fp8", [1]])
        self.assertEqual(shapes["c.weight"], ["bf16", [3]])
        # compressed-tensors MXFP4: the same uint8 weight_packed, its block scales E8M0 (uint8).
        mx = {"d.weight_packed": {"dtype": "U8", "shape": [512, 128], "data_offsets": [0, 65536]},
              "d.weight_scale": {"dtype": "U8", "shape": [512, 8], "data_offsets": [65536, 69632]}}
        _, elems, shapes = round_facts.parse_safetensors_header(mx, 4)
        self.assertEqual(shapes["d.weight_packed"], ["mxfp4", [512, 128]])
        self.assertEqual(round_facts.linear_shape("d.weight_packed", "mxfp4", [512, 128],
                                                  elems["d.weight_packed"], "compressed-tensors"), (512, 256, 1))

    def test_gguf_sizes_from_offsets(self):
        def s(text):
            raw = text.encode()
            return struct.pack("<Q", len(raw)) + raw
        buf = b"GGUF" + struct.pack("<IQQ", 3, 2, 0)
        buf += s("x") + struct.pack("<I", 1) + struct.pack("<Q", 64) + struct.pack("<IQ", 99, 0)
        buf += s("y") + struct.pack("<I", 1) + struct.pack("<Q", 32) + struct.pack("<IQ", 1, 96)
        _, tensors, elems, shapes = round_facts.parse_gguf(buf)
        self.assertEqual(tensors, {"x": 96, "y": 64})  # x (an unknown type) by the next offset
        self.assertEqual(elems, {"x": 64, "y": 32})
        self.assertEqual(shapes, {"x": ["gguf:type99", [64]], "y": ["gguf:F16", [32]]})

    def test_a_table_read_on_a_later_try_is_no_longer_unread(self):
        # Two pairs share a drafter table: the first pair's read fails, the second's succeeds.
        pair = lambda target: {"target_repo": f"org/{target}@1 Q4_K_M", "target": "a",
                               "drafters": {"dflash": "z/d@2"}}
        registry = {"pairs": [pair("t1"), pair("t2")]}
        calls = []

        def read(at, files, shas):
            calls.append(at)
            if at == "z/d@2" and calls.count("z/d@2") == 1:
                raise OSError("HTTP 503")
            return {"meta": {}, "tensors": {"w": 1}, "elems": {"w": 1}, "shapes": {"w": ["bf16", [1]]}}

        saved = []
        with contextlib.redirect_stderr(io.StringIO()):
            failed = round_facts.refresh_tables(registry, {}, read, lambda t: saved.append(len(t)))
        self.assertEqual(failed, set())  # read on the second pair's try
        self.assertEqual(calls.count("z/d@2"), 2)
        self.assertEqual(saved[-1], 3)  # both targets and the drafter, saved after each read

    def test_only_measured_modes_need_their_tables(self):
        # A pair measured with DFlash advertises an untested DFlash2: only DFlash's table is consumed.
        pair = {"target_repo": "org/t@1 NVFP4", "target": "a",
                "drafters": {"dflash": "z/d@2", "dflash2": "z/d2@3"},
                "tune": {"measurements": [{"config": "plain"}, {"config": "dflash:7"}], "drafters": []}}
        keys = round_facts.consumed_tables({"pairs": [pair]}, pair)
        self.assertEqual(keys, {"org/t@1 NVFP4", "drafter:z/d@2"})
        # MTP from the target's own layers reads no drafter table; a separate MTP drafter's is read.
        pair["tune"] = {"measurements": [{"config": "mtp:3"}], "drafters": [{"kind": "gemma4_assistant"}]}
        pair["drafters"] = {"gemma4_assistant": "g/a@4"}
        self.assertEqual(round_facts.consumed_tables({"pairs": [pair]}, pair),
                         {"org/t@1 NVFP4", "drafter:g/a@4"})

    def test_nested_untied_head_is_the_head(self):
        # dense.cpp head_tensor accepts language_model.lm_head.weight: the head, not body; the
        # embedding then is no tied head.
        self.assertEqual(round_facts.tensor_class("language_model.lm_head.weight", False, 0, 0), "head")
        self.assertEqual(round_facts.tensor_class("lm_head.weight", False, 0, 0), "head")
        table = {"meta": {}, "tensors": {"model.embed_tokens.weight": 100, "language_model.lm_head.weight": 100},
                 "elems": {"model.embed_tokens.weight": 50, "language_model.lm_head.weight": 50}}
        b, _, _, _ = round_facts.classes(table)
        self.assertEqual((b["head"], b["embed"]), (100, 100))
        self.assertNotIn("body", b)

    def test_autoround_qweight_is_read_as_its_packing(self):
        # AutoRound names its layout in packing_format (formats.cpp): GPTQ's words by default.
        self.assertEqual(round_facts.qweight_method({"quant_method": "auto-round"}), "gptq")
        self.assertEqual(round_facts.qweight_method({"quant_method": "intel/auto-round",
                                                     "packing_format": "auto_round:auto_awq"}), "awq")
        meta, _ = round_facts._config_meta({"quantization_config": {"quant_method": "auto-round",
                                                                    "packing_format": "auto_round:auto_awq"}})
        self.assertEqual(meta["packing_format"], "auto_round:auto_awq")
        # A GPTQ-packed [k/8, n] qweight of 4096x1024 from an AutoRound checkpoint is a linear.
        shapes = {"model.layers.0.mlp.up_proj.qweight": ["int4", [512, 4096]]}
        table = {"meta": {"quant_method": "auto-round"}, "tensors": {}, "shapes": shapes,
                 "elems": {"model.layers.0.mlp.up_proj.qweight": 4096 * 4096}}
        got = round_facts.linears(table, ("body",))
        self.assertEqual([(g["n"], g["k"]) for g in got], [(4096, 4096)])

    def test_four_bit_integers_as_the_converter_keeps_them(self):
        # By the published group, which the scales' shape tells: 32, 128, one a row.
        shapes = {"a.weight_scale": ["bf16", [512, 80]], "b.scales": ["f16", [20, 512]],
                  "c.weight_scale": ["bf16", [512, 1]], "d.weight_scale": ["bf16", [512, 40]]}
        kept = [round_facts.kept_int4(name, 512, 2560, shapes)
                for name in ("a.weight_packed", "b.qweight", "c.weight_packed", "d.weight_packed", "e.qweight")]
        self.assertEqual(kept, ["u4_g32_zp_fp16", "u4_g128_zp_fp16", "u4_g128_zp_fp16", "u4_g64_zp_fp16", "int4"])
        self.assertEqual(round_facts.kept_int4("a.weight_packed", 512, 2592, {"a.weight_scale": ["bf16", [512, 81]]}),
                         "u4_g32_zp_fp16")

    def test_nested_quantization_and_newer_ggml_types(self):
        meta, bits = round_facts._config_meta({"text_config": {"quantization_config": {"quant_method": "gptq",
                                                                                       "bits": 4}}})
        self.assertEqual((meta["quant_method"], bits), ("gptq", 4))
        self.assertEqual(round_facts.GGML_NAMES[40], "NVFP4")
        self.assertEqual(round_facts.GGML_BLOCKS[40], (64, 36))

    def test_norms_by_role_and_int8(self):
        # Nemotron-H's grouped SSM norm is 2-D, no linear; compressed-tensors W8A16 reads int8.
        self.assertIsNone(round_facts.linear_shape("blk.0.ssm_norm.weight", "gguf:F32", [512, 8], 4096, ""))
        self.assertIsNone(round_facts.linear_shape("model.layers.0.mixer.norm.weight", "bf16", [8, 512], 4096, ""))
        self.assertEqual(round_facts.safetensors_format("a.weight", "I8", 8), "int8")
        self.assertEqual(round_facts.linear_shape("a.weight", "int8", [512, 256], 131072, "compressed-tensors"),
                         (512, 256, 1))

    @staticmethod
    def shaped(shapes: dict, meta: dict | None = None, bytes_per: float = 1.0) -> dict:
        """A table from {name: [format, dims, parameters]}: `bytes_per` bytes a parameter."""
        return {"meta": meta or {}, "tensors": {n: int(e * bytes_per) for n, (f, d, e) in shapes.items()},
                "elems": {n: e for n, (f, d, e) in shapes.items()},
                "shapes": {n: [f, d] for n, (f, d, e) in shapes.items()}}

    def test_gguf_linears_tied_head_experts_and_mtp(self):
        meta = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 2,
                "qwen35moe.nextn_predict_layers": 1}
        target = self.shaped({
            "token_embd.weight": ["gguf:Q6_K", [256, 1000], 256000],
            "blk.0.attn_q.weight": ["gguf:Q4_K", [256, 512], 131072],
            "blk.0.attn_k.weight": ["gguf:Q4_K", [256, 64], 16384],
            "blk.0.ssm_conv1d.weight": ["gguf:F32", [4, 512], 2048],  # a convolution: no linear
            "blk.0.attn_norm.weight": ["gguf:F32", [256], 256],
            "blk.0.ffn_up_exps.weight": ["gguf:Q4_K", [256, 128, 8], 262144],
            "blk.1.nextn.eh_proj.weight": ["gguf:Q8_0", [512, 256], 131072],
            "blk.1.ffn_up_exps.weight": ["gguf:Q4_K", [256, 128, 8], 262144]}, meta)
        facts = round_facts.round_facts(self.pair(["mtp:3"]), {"org/t@1 Q4_K_M": target}, {})
        head = {"format": "gguf:Q6_K", "n": 1000, "k": 256, "count": 1, "head": True, "expert": False}
        self.assertEqual(facts["target"]["linears"], [
            {"format": "gguf:Q4_K", "n": 64, "k": 256, "count": 1, "head": False, "expert": False},
            {"format": "gguf:Q4_K", "n": 512, "k": 256, "count": 1, "head": False, "expert": False},
            {"format": "gguf:Q4_K", "n": 128, "k": 256, "count": 8, "head": False, "expert": True}, head])
        self.assertEqual(facts["drafters"]["mtp"]["linears"], [
            {"format": "gguf:Q8_0", "n": 256, "k": 512, "count": 1, "head": False, "expert": False},
            {"format": "gguf:Q4_K", "n": 128, "k": 256, "count": 8, "head": False, "expert": True}])
        self.assertEqual(facts["drafters"]["mtp"]["head"]["linears"], [head])  # per draft, apart

    def test_checkpoint_linears_as_published_and_converted(self):
        target = self.shaped({
            "model.embed_tokens.weight": ["bf16", [1000, 256], 256000],
            "lm_head.weight": ["nvfp4", [1000, 128], 256000],
            "model.layers.0.self_attn.q_proj.weight": ["nvfp4", [512, 128], 131072],
            "model.layers.0.self_attn.q_proj.weight_scale": ["fp8", [512, 16], 0],
            "model.layers.0.mlp.experts.gate_up_blocks": ["mxfp4", [8, 128, 8, 16], 262144],
            "model.layers.0.mlp.experts.down_proj": ["bf16", [8, 256, 128], 262144],
            "model.layers.0.linear_attn.conv1d.weight": ["bf16", [512, 1, 4], 2048],
            "model.layers.0.mlp.gate.weight": ["bf16", [8, 256], 2048]},
            {"expert_count": 8, "expert_used_count": 2}, 0.5)
        drafter = self.shaped({"layers.0.mlp.up_proj.weight": ["bf16", [512, 256], 131072],
                               "layers.0.conv.base_kernel": ["bf16", [2, 2, 256], 1024]},
                              {"block_size": 8}, 2)
        registry = {"kinds": {"dflash": {"quant": "q8"}}}
        tables = {"org/t@1 Q4_K_M": target, "drafter:z/d@2": drafter}
        facts = round_facts.round_facts(self.pair(["dflash:7"], {"dflash": "z/d@2"}), tables, registry)
        head = {"format": "nvfp4", "n": 1000, "k": 256, "count": 1, "head": True, "expert": False}
        self.assertEqual(facts["target"]["linears"], [
            {"format": "bf16", "n": 8, "k": 256, "count": 1, "head": False, "expert": False,
             "moe": "router"},
            {"format": "nvfp4", "n": 512, "k": 256, "count": 1, "head": False, "expert": False},
            {"format": "bf16", "n": 256, "k": 128, "count": 8, "head": False, "expert": True},
            {"format": "mxfp4", "n": 128, "k": 256, "count": 8, "head": False, "expert": True}, head])
        dflash = facts["drafters"]["dflash"]
        self.assertEqual(dflash["linears"],
                         [{"format": "conv:q8", "n": 512, "k": 256, "count": 1, "head": False, "expert": False}])
        self.assertEqual(dflash["head"]["linears"], [head])

    def test_awq_and_gptq_qweight_orientation(self):
        # AWQ: qweight [k, n / 8]; GPTQ: [k / 8, n]; compressed-tensors weight_packed: [n, k / 8].
        self.assertEqual(round_facts.linear_shape("a.qweight", "int4", [256, 64], 256 * 512, "awq"), (512, 256, 1))
        self.assertEqual(round_facts.linear_shape("a.qweight", "int4", [32, 512], 256 * 512, "gptq"), (512, 256, 1))
        self.assertEqual(round_facts.linear_shape("a.weight_packed", "int4", [512, 32], 256 * 512,
                                                  "compressed-tensors"), (512, 256, 1))
        # A qweight of a method whose orientation is not known: no linear rather than a guess.
        self.assertIsNone(round_facts.linear_shape("a.qweight", "int4", [256, 64], 256 * 512, "auto-round"))
        # A dense MXFP4 weight's blocks [n, k / 32, 16].
        self.assertEqual(round_facts.linear_shape("a.weight_blocks", "mxfp4", [512, 8, 16], 512 * 256, ""),
                         (512, 256, 1))

    def test_row_tables_are_in_no_pass(self):
        # DFlash2's selector codebooks are read a few rows by id: neither its bytes nor a linear.
        target = self.table({"output.weight": (10, 40), "blk.0.attn_q.weight": (5, 20)})
        drafter = self.shaped({"layers.0.mlp.up_proj.weight": ["bf16", [512, 256], 131072],
                               "candidate_selector.predecessor_codebook": ["bf16", [1000, 256], 256000],
                               "candidate_selector.successor_codebook": ["bf16", [1000, 256], 256000]},
                              {"block_size": 8}, 2)
        facts = round_facts.round_facts(self.pair(["dflash2:7"], {"dflash2": "z/d@2"}),
                                        {"org/t@1 Q4_K_M": target, "drafter:z/d@2": drafter}, {})
        dflash2 = facts["drafters"]["dflash2"]
        self.assertEqual((dflash2["bytes"], dflash2["params"]), (262144, 131072))
        self.assertEqual(len(dflash2["linears"]), 1)

    def test_a_sidecar_runs_the_targets_head(self):
        meta = {"general.architecture": "nemotron_h_moe", "nemotron_h_moe.block_count": 1,
                "nemotron_h_moe.nextn_predict_layers": 1}
        target = self.shaped({"output.weight": ["gguf:Q6_K", [256, 1000], 256000],
                              "blk.0.attn_q.weight": ["gguf:Q4_0", [256, 256], 65536]})
        side = self.shaped({"blk.0.attn_q.weight": ["gguf:Q4_0", [256, 512], 131072],
                            "output.weight": ["gguf:Q4_0", [256, 1000], 256000]}, meta)
        registry = {"models": [{"drafters": [{"kind": "nemotron_h_mtp", "repo": "b/g", "gguf": "m"}]}]}
        facts = round_facts.round_facts(self.pair(["mtp:2"], {"nemotron_h_mtp": "b/g@3"}, ("nemotron_h_mtp",)),
                                        {"org/t@1 Q4_K_M": target, "drafter:b/g@3:m.gguf": side}, registry)
        self.assertEqual(facts["drafters"]["mtp"]["linears"], [
            {"format": "gguf:Q4_0", "n": 512, "k": 256, "count": 1, "head": False, "expert": False}])
        self.assertEqual(facts["drafters"]["mtp"]["head"]["linears"], [
            {"format": "gguf:Q6_K", "n": 1000, "k": 256, "count": 1, "head": True, "expert": False}])

    def test_embeddings_by_role_and_the_sidecar_first(self):
        meta = {"expert_count": 8, "expert_used_count": 2}
        target = self.table({"backbone.embeddings.weight": (700, 350), "lm_head.weight": (10, 40),
                             "backbone.layers.0.mixer.q_proj.weight": (5, 20),
                             "mtp.layers.0.q_proj.weight": (90, 90)}, meta)
        side = self.table({"blk.0.attn_q.weight": (3, 12)})
        registry = {"models": [{"drafters": [{"kind": "nemotron_h_mtp", "repo": "b/g", "gguf": "m"}]}]}
        tables = {"org/t@1 Q4_K_M": target, "drafter:b/g@3:m.gguf": side}
        facts = round_facts.round_facts(self.pair(["mtp:2"], {"nemotron_h_mtp": "b/g@3"}, ("nemotron_h_mtp",)),
                                        tables, registry)
        self.assertEqual(facts["target"], {"bytes": 15, "params": 60})  # no embedding table read
        mtp = facts["drafters"]["mtp"]
        self.assertEqual((mtp["bytes"], mtp["head"]["bytes"]), (3, 10))  # the sidecar, not mtp.* (90)

    def test_a_drafter_as_its_kind_attaches_it(self):
        assistant = self.table({"model.layers.0.mlp.up_proj.weight": (2 * 65536, 65536),
                                "model.layers.0.input_layernorm.weight": (64, 32),
                                "model.embed_tokens.weight": (2 * 400 * 256, 400 * 256)}, {"vocab_size": 400})
        registry = {"kinds": {"gemma4_assistant": {"quant": "q8", "proposal_rows": 100}},
                    "models": [{"drafters": [{"kind": "gemma4_assistant", "repo": "g/a"}]}]}
        target = self.table({"output.weight": (10, 40), "blk.0.attn_q.weight": (5, 20)})
        facts = round_facts.round_facts(self.pair(["mtp:3"], {"gemma4_assistant": "g/a@1"}, ("gemma4_assistant",)),
                                        {"org/t@1 Q4_K_M": target, "drafter:g/a@1": assistant}, registry)
        # q8 projection (65536 x 34/32), the norm kept (64), the head's 100 of 400 rows in Q8 too.
        self.assertEqual(facts["drafters"]["mtp"], {"bytes": 69632 + 64 + 100 * 256 * 34 // 32,
                                                    "params": 65536 + 32 + 100 * 256, "rows": 1, "per_draft": True})

    def test_assistant_linears_converted_and_its_head_over_proposal_rows(self):
        assistant = self.shaped({"model.layers.0.mlp.up_proj.weight": ["bf16", [256, 256], 65536],
                                 "model.layers.0.input_layernorm.weight": ["bf16", [256], 256],
                                 "model.embed_tokens.weight": ["bf16", [400, 256], 102400]},
                                {"vocab_size": 400}, 2)
        registry = {"kinds": {"gemma4_assistant": {"quant": "q8", "proposal_rows": 100}},
                    "models": [{"drafters": [{"kind": "gemma4_assistant", "repo": "g/a"}]}]}
        target = self.table({"output.weight": (10, 40), "blk.0.attn_q.weight": (5, 20)})
        facts = round_facts.round_facts(self.pair(["mtp:3"], {"gemma4_assistant": "g/a@1"}, ("gemma4_assistant",)),
                                        {"org/t@1 Q4_K_M": target, "drafter:g/a@1": assistant}, registry)
        self.assertEqual(facts["drafters"]["mtp"]["linears"], [
            {"format": "conv:q8", "n": 256, "k": 256, "count": 1, "head": False, "expert": False},
            {"format": "conv:q8", "n": 100, "k": 256, "count": 1, "head": True, "expert": False}])
        self.assertNotIn("linears", facts["target"])  # a table without shapes lists none

    def test_stale_facts_are_not_kept(self):
        old = {"target": "w", "drafters": {"dflash": "z/d@1"}, "generation": "sm89",
               "tune": {"key": {"gpu": "ad104:60sm"}}, "round_facts": {"drafters": {"dflash": {}}}}
        new = {"target": "w", "drafters": {"dflash": "z/d@1"}, "generation": "sm89", "target_repo": "t",
               "tune": {"key": {"gpu": "ad104:60sm"}, "measurements": [{"config": "mtp:3"}, {"config": "plain"}]}}
        with contextlib.redirect_stderr(io.StringIO()):
            out = registry_add.put_pair([old], new)
        self.assertNotIn("round_facts", out[0])

    def test_a_new_tune_keeps_the_facts_and_board(self):
        old = {"target": "w", "drafters": {"dflash": "z/d@1"}, "generation": "sm89",
               "tune": {"key": {"gpu": "ad104:60sm"}}, "round_facts": {"x": 1}, "lab_board": "0x2782"}
        new = {"target": "w", "drafters": {"dflash": "z/d@1"}, "generation": "sm89",
               "tune": {"key": {"gpu": "ad104:60sm"}}}
        out = registry_add.put_pair([old], new)
        self.assertEqual(out, [dict(new, round_facts={"x": 1}, lab_board="0x2782")])

def user_run(**profile_extra) -> dict:
    """A kit file with one spec run validate.py accepts as a registry candidate."""
    sha = "cd" * 32
    meas = []
    for f in ("math", "code", "prose", "thinking"):
        meas.append({"config": "plain", "family": f, "prompts": 8, "tokens": 1000, "seconds": 20.0,
                     "rounds": 0, "accepted": 0, "tok_s": 50.0})
        meas.append({"config": "mtp:3", "family": f, "prompts": 8, "tokens": 1050, "seconds": 9.0,
                     "rounds": 300, "accepted": 750})
    profile = {"key": {"gpu": "ad106:34sm", "engine": "ninferno-spec-1"}, "settings": "greedy",
               "drafters": [{"name": "mtp", "status": "accepted"}], "measurements": meas}
    profile.update(profile_extra)
    reasons = ("hw_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown", "sw_thermal_slowdown")
    return {"schema": "ninferno-user-run/1.1", "kit": {"version": "1"}, "created": "2026-10-29T00:00:00Z",
            "ninferno": {"version": "NInferno 0.1.0"}, "host": {"on_battery": False},
            "card": {"smi": {"name": "NVIDIA GeForce RTX 4060 Ti", "pci.device_id": "0x280510DE"},
                     "plan_device": {"name": "NVIDIA GeForce RTX 4060 Ti"}},
            "runs": [{"id": "q9", "repo": "org/m", "quant": "Q4_K_M", "mode": "spec",
                      "plan": {"speculation": {"round_cost": {"mtp:3": 1.5}, "source": "x"}},
                      "manifest": {"target": {"engine": "qwen3_5"},
                                   "drafters": [{"name": "mtp", "kind": "mtp", "status": "embedded"}]},
                      "target": {"revision": "1" * 40, "weights": [{"sha256": sha, "bytes": 1}]},
                      "profile": profile, "publish": {"measured_on": "NVIDIA GeForce RTX 4060 Ti user-kit"},
                      "telemetry": {"t": [0.0], "reason_fields": "clocks_event_reasons",
                                    "marks": [{"name": "spec-tune", "start": 0, "end": 1}],
                                    "columns": {f"clocks_event_reasons.{r}": ["Not Active"] for r in reasons}}}]}


class UserRun(unittest.TestCase):
    def test_candidate_becomes_a_user_pair(self):
        pair = registry_add.user_pair(user_run(), "")
        self.assertEqual(pair["target"], "cd" * 32)
        self.assertEqual(pair["target_repo"], "org/m@" + "1" * 40 + " Q4_K_M")
        self.assertEqual(pair["generation"], "sm89")
        self.assertEqual(pair["board"], "0x2805")
        self.assertNotIn("lab_board", pair)  # never a lab board's rates, even of a lab class
        self.assertEqual(pair["user_kit"]["measured_on"], "NVIDIA GeForce RTX 4060 Ti user-kit")

    def test_not_a_candidate_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            registry_add.user_pair(user_run(skipped=["mtp:5"]), "")
        self.assertIn("not a registry candidate", str(e.exception))
        bad = user_run()
        bad["card"]["plan_device"]["name"] = "NVIDIA GeForce RTX 4090"
        with self.assertRaises(SystemExit):
            registry_add.user_pair(bad, "")

    def test_user_pairs_are_recorded_apart_and_never_over_a_lab_pair(self):
        pair = registry_add.user_pair(user_run(), "")
        reg, user = {"pairs": []}, {}
        registry_add.put_user_pair(reg, user, pair)
        registry_add.put_user_pair(reg, user, json.loads(json.dumps(pair)))  # a re-run replaces
        self.assertEqual(len(user["user_pairs"]), 1)
        self.assertEqual(reg["pairs"], [])
        other = json.loads(json.dumps(pair))
        other["board"] = "0x2803"  # another board of the class is another entry
        registry_add.put_user_pair(reg, user, other)
        self.assertEqual(len(user["user_pairs"]), 2)
        lab = {"target": pair["target"], "tune": {"key": {"gpu": "ad106"}}}
        with self.assertRaises(SystemExit) as e:
            registry_add.put_user_pair({"pairs": [lab]}, {}, pair)
        self.assertIn("its measurement stands", str(e.exception))

    def test_the_lab_pair_is_found_by_chip_not_board(self):
        # A user's 2080 Ti Rev. A against a lab pair on the non-A board: one chip, TU102.
        pair = registry_add.user_pair(user_run(), "")
        pair["board"], pair["tune"]["key"]["gpu"] = "0x1E07", "tu102:68sm"
        lab = {"target": pair["target"], "lab_board": "0x1E04", "tune": {"key": {"gpu": "tu102:68sm"}}}
        with self.assertRaises(SystemExit):
            registry_add.put_user_pair({"pairs": [lab]}, {}, pair)
        # A lab pair keyed by the chip alone ("tu102"), no board.
        lab = {"target": pair["target"], "tune": {"key": {"gpu": "tu102"}}}
        with self.assertRaises(SystemExit):
            registry_add.put_user_pair({"pairs": [lab]}, {}, pair)
        # Another chip of the generation is another card.
        lab = {"target": pair["target"], "lab_board": "0x2504", "tune": {"key": {"gpu": "ga106:28sm"}}}
        user = {}
        registry_add.put_user_pair({"pairs": [lab]}, user, pair)
        self.assertEqual(len(user["user_pairs"]), 1)

    def test_an_unknown_board_is_refused(self):
        # A board the facts table does not list: its chip is unknown, not the class's.
        pair = registry_add.user_pair(user_run(), "")
        pair["board"] = "0xFFFF"
        with self.assertRaises(SystemExit) as e:
            registry_add.put_user_pair({"pairs": []}, {}, pair)
        self.assertIn("chip is unknown", str(e.exception))

    def test_lab_boards_are_their_classes_chips(self):
        for gpu, board in registry_add.LAB_BOARDS.items():
            self.assertEqual(registry_add.chip_of_board(board), registry_add.chip(gpu), gpu)
        self.assertEqual(registry_add.chip_of_board("0x1E04"), "tu102")
        self.assertEqual(registry_add.chip_of_board("0x2503"), "ga106")
        self.assertEqual(registry_add.chip_of_board("nonsense"), "")

    def test_cli_needs_accept_user(self):
        with tempfile.TemporaryDirectory() as d:
            run, reg, users = Path(d) / "run.json", Path(d) / "reg.json", Path(d) / "user_pairs.json"
            run.write_text(json.dumps(user_run()), encoding="utf-8")
            reg.write_text(json.dumps({"version": 7, "models": [], "pairs": []}), encoding="utf-8")
            argv = ["registry_add.py", "--from-user-run", str(run), "--registry", str(reg),
                    "--user-pairs", str(users)]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                with unittest.mock.patch.object(sys, "argv", argv):
                    registry_add.main()
            with unittest.mock.patch.object(sys, "argv", argv + ["--accept-user"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(registry_add.main(), 0)
            # The registry the engine embeds is untouched; the user pair is in its own file.
            self.assertEqual(json.loads(reg.read_text(encoding="utf-8"))["version"], 7)
            written = json.loads(users.read_text(encoding="utf-8"))
            self.assertEqual((written["version"], len(written["user_pairs"])), (1, 1))

if __name__ == "__main__":
    unittest.main()
