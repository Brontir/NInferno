Run `python3 verify.py` here to check cells.csv. To recover the author's layout, extract replay.tgz
and copy the other .tgz files alongside its contents. The rest of this page uses that layout.

# Supplementary Mamba2 scan check

This adds an untimed synchronization after all host-to-device uploads
and validates the entire reset state before either eager launch in
the 42 initial cases. It uses the two production translation units
from the held-out comparison, unchanged. See the accompanying PR packet
for the original screens and code generation. The original source
was 67c01e1615794364271e4882c80ebf664e36d1f8.

Verify the archive from its root with Python 3.10+ and sha256sum.

```bash
sha256sum --quiet -c SHA256SUMS
python3 verify.py
```

Replay on Linux with CUDA, using 86, 89 or 120a to match the board.

```bash
mkdir replay
tar -xzf heldsync.tgz -C replay
(cd replay && bash run.sh 86 12 102533 >run.csv 2>test.log)
```

The timing harness requires admission by both production routes.
Input, output, state and guards are compared. Cold runs follow a
scrub. Warm graphs are primed. Every arm starts with the same state.
For each reverse-order pair, take the geometric mean of the two
observations per arm. Report separate medians of times, within-pair
ratios and differences and geometric means across cases. No complete
model throughput was measured.
