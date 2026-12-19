# Relative projection races

These are the frozen compressed benchmark inputs for the [fit and replay](../../../../docs/maintainer/route-regret.md#relative-kernel-selection).
Keep the original file bytes when reproducing the generated C++ include. The data contain
projection geometry, device facts, schedule names and timings in microseconds. The holdout
also contains the original ranking, control and grouping labels. Neither file contains
model weights or customer prompts.

| Input | SHA-256 |
| --- | --- |
| holdout.jsonl.gz | `d3a2d70b3b48d5bb2d1814f894669050e446dec2a43a82015cf5845f27f1e5ce` |
| train.jsonl.gz | `4d144326364025bbb35407c4bf52c70498883243f5f469e193dc06f83d3dba7d` |

Run the tools from the repository root. The reference fit used CPython 3.14.4, NumPy 2.5.5
and LightGBM 4.7.0. The fitter records the kernel input manifest of the source tree. Use
matching native Linux feature exporters for each architecture. The original
holdout order is the pre-cluster reference. Supply the three native hosts to
evaluate the current fit, which uses the same timings and a different ranking. Changing the fit inputs requires
new independent evaluation. Keep the final sweep out of the selection rule.
