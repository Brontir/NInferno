"""CPU checks for cards absent from the registry. Optionally pass --host EXE --arch 89."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import manifest
import prepare

DRIVER = dict(sm_clock_khz=2600000, memory_clock_khz=10500000, memory_bus_bits=192)
MEMORY = 12 << 30
L2 = 48 << 20
CHIP = {86: "ga103", 89: "ad104", 120: "gb203"}
KEYS = [("q4k", "a8", "add", 4096, 4096, t) for t in (1, 4)]


def replay(arch, driver):
    fields = {"schema": "ninferno-fingerprint/1", "options.maintainer.route_policy": "evidence",
              "facts.cc_major": arch // 10, "facts.cc_minor": arch % 10, "build.arch": arch,
              "facts.chip": CHIP[arch], "facts.sms": 60, "facts.pci_device_id": 65534,
              "facts.l2_bytes": L2, "facts.global_bytes": MEMORY}
    fields.update({"facts.driver." + k: v for k, v in driver.items()})
    text = "".join(f"{k}\t{v}\n" for k, v in fields.items())
    return manifest.compact(dict(event="server_start", decision=dict(canonical=text)))["board"]


class Driver(unittest.TestCase):
    host, arch = None, None

    def test_driver_roundtrip(self):
        for driver in ({}, DRIVER):
            board = replay(89, driver)
            answer = dict(chip="ad104", sms=60, shortlist=[])
            response = subprocess.CompletedProcess([], 0, stdout=prepare.encode(answer)*len(KEYS))
            with patch.object(subprocess, "run", return_value=response) as run:
                prepare.candidates(Path("server"), board, KEYS)
            for raw in run.call_args.kwargs["input"].splitlines():
                query = json.loads(raw)
                self.assertEqual(query["global_bytes"], MEMORY)
                if driver:
                    self.assertEqual(query["driver"], dict(driver, l2_bytes=L2))
                else:
                    self.assertNotIn("driver", query)
            # Extra replay inputs never alter the engine's portable table schema.
            table = json.loads(prepare.table_bytes(dict(board=board, rows=[])))
            self.assertEqual(table[1], [89, 60, 65534, "ad104"])

    def test_partial_driver(self):
        with self.assertRaisesRegex(ValueError, "incomplete driver"):
            replay(89, dict(memory_bus_bits=192))

    def test_unknown_pci_on_host(self):
        if not self.host or self.arch not in CHIP:
            self.skipTest("requires --host and a supported --arch")
        build = {}
        unknown = prepare.candidates(self.host, replay(self.arch, {}), KEYS)
        replayed = prepare.candidates(self.host, replay(self.arch, DRIVER), KEYS, build=build)
        if build["relative_fit"] != {"active"}:
            # A stale fit ranks nothing on any board. The driver replay must still open
            # the native measurement menu, which needs the same board facts.
            self.assertEqual(build["relative_fit"], {"stale"})
            self.assertEqual(replayed, {key: [] for key in KEYS})
            unknown = prepare.candidates(self.host, replay(self.arch, {}), KEYS, unscored=True)
            replayed = prepare.candidates(self.host, replay(self.arch, DRIVER), KEYS,
                                          unscored=True)
            print("Relative model stale. Checked the driver replay on the native menu.",
                  file=sys.stderr)
        for key in KEYS:
            self.assertEqual(unknown[key], [])
            self.assertIn("ggml_vec", replayed[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", type=Path)
    parser.add_argument("--arch", type=lambda s: int(s.removesuffix("a")))
    args, rest = parser.parse_known_args()
    Driver.host, Driver.arch = args.host, args.arch
    unittest.main(argv=[__file__, *rest])
