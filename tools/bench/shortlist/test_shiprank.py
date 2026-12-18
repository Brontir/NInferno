"""Run with python3 -B test_shiprank.py. Needs only the runtime kit and shapecheck."""
from pathlib import Path
import gzip
import io
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
import shiprank as sr

E, R, H, J = 'r8.w4r1', 'ggml_vec', 'rmma.m1.n1.w1x4', 'rmma.m1.n1.w1x8'
BOARD = dict(cc=89, sms=60, pci_id=0x2782)
KEY = ('q4k','a8','add',4096,4096,1)
TAG = (89,1,'q4k','a8','add')
LEGAL = (E, R, H, J)


def donor(sms, *, pci=1, repo='other/base', n=2048, k=4096, costs=None):
    return sr._Source(sms, sr._pci(pci), sr._repo(repo), n, k,
                      costs or {E:0, R:1, H:2, J:8})


class TestHints(unittest.TestCase):
    def hint(self, *rows, board=BOARD, repo='org/model', names=LEGAL, key=KEY, e=E, r=R):
        return sr.recommend(board, key, names, e, r, {TAG:rows}, repo)

    def test_denials(self):
        a,b = donor(80),donor(90,pci=2)
        self.assertEqual(self.hint(a,b), H)
        for excluded in (donor(60,pci=2), donor(80,pci=2), donor(90,pci='0x2782'),
                         donor(90,repo='ORG/Model/'), donor(90,n=4096,k=4096)):
            self.assertIsNone(self.hint(a,excluded))
        self.assertIsNone(self.hint(a))
        self.assertIsNone(self.hint(a,b,repo=''))
        self.assertIsNone(self.hint(a,b,board=dict(BOARD,pci_id=None)))
        self.assertIsNone(self.hint(a,b,key=(*KEY[:-1],4)))
        self.assertIsNone(self.hint(a,b,names=(E,R)))
        self.assertIsNone(self.hint(a,b,names=(E,H)))
        self.assertEqual(self.hint(a,b,e=R), E)  # two policies picked one name

    def test_distance_intersection_and_ties(self):
        a,b = donor(80),donor(90,pci=2)
        missing = donor(100,pci=3,costs={E:0,R:1,J:2})
        self.assertEqual(self.hint(a,b,missing), J)  # H absent on one of three
        self.assertIsNone(self.hint(a,b,missing,names=(E,R,H)))
        far = donor(80,n=1,k=1,costs={E:0,R:1,J:1})
        self.assertEqual(self.hint(far,a,b), H)  # only nearest shape per donor
        tie = donor(90,pci=2,costs={E:0,R:1,H:8,J:2})
        self.assertEqual(self.hint(a,tie,names=list(reversed(LEGAL))), min(H,J))
        self.assertEqual(self.hint(a,b,donor(70,pci=3),donor(5,pci=4,costs={E:0})), H)

    def test_frozen_file(self):
        db = HERE/'shiprank.db'
        pool = sr.load(db)
        self.assertTrue(pool)
        for tag,group in pool.items():
            self.assertGreaterEqual(len({s.sms for s in group}), 2)
        for marker in (b'NVIDIA',b'GeForce',b'raw/',b'unsloth/',b'trial_sha',b'_us'):
            self.assertNotIn(marker, gzip.decompress(db.read_bytes()))
        with self.assertRaises((ValueError, EOFError, OSError)):
            sr.load(io.BytesIO(db.read_bytes()[:-5]))


if __name__ == '__main__':
    unittest.main()
