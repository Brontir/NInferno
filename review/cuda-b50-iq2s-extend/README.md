# IQ2_S GateUp confirmation for PR 2426

The original proof archive is unchanged. The only change to verify.py
is limiting the phase loop to proof. This folder contains two fresh
runs on 4090 and 5090 after the first four boards. Inputs are the
three pinned expert pairs and generated activations with generated
routes. No full model or server measurement.

Run python3 -B verify.py > rebuilt.csv here and compare with cells.csv.
Extract kits/proof.tgz into a clean directory, with CUDA 12.8 and
Python 3 available. Run bash run.sh 89 7 28463 >run.csv 2>test.log
on the 4090 or use 120a on the 5090. The downloads are digest checked.
Original notes and method are in ../cuda-b50-iq2s-prompt.

Rows with primary=1 compare against the fastest matching tile, in
vs_best. Both boards cleared 5% on all 21 cells. The 4090 balanced
secondary set includes two smaller improvements, the lowest 1.004x.
