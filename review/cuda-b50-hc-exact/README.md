# Exact Q8 HC Up on smaller devices

Base #2409 at 58d0d77c0b314773c4c8d0c5025d15e516a0124d. Only the decision
in the non-dependent exact path changes. The upstream variants are unchanged.

## Replay

From this directory on a Linux host with Python 3, CUDA 12.8 and Bash, set
arch to 86 or 89. The extractor reads pinned ranges from the public Qwen4
35B-A3B UD-IQ3_XXS GGUF. Each of the 24 ranges and the three combined
files has a SHA-256 digest. The repository has no weights.

```sh
sha256sum -c SHA256SUMS
python3 verify.py > recomputed.csv
cmp cells.csv recomputed.csv
arch=89
(cd kits && python3 fetch_public.py)
for kit in q8real587093 q8chain587093 e507proof; do
  mkdir "$kit"
  tar -xzf "kits/$kit.tgz" -C "$kit"
  bash "$kit/run.sh" "$arch" "$PWD/kits"
done
```

The graph probe uses the product translation unit and a small runtime fixture
for device facts, allocations and the exact route. It replays two consecutive
public mix calls, identifies the actual Up kernels and geometries, substitutes
stock Up into the graph, and compares all output bytes. It also exercises the
scalar and column-invariance checks from the repository. See dispatch.log.
It is a targeted test on devices below 64 SMs.

## Reading the evidence

- screen uses seed 41031 and 14 trials. confirm and repeat use seed 93047,
  24 trials and the first rule for all widths 5–16 (kit proof). The shape
  probe uses kit hold, ten trials, eight synthetic sizes and separate stress
  inputs. It does not replace the real-weight runs. The first rule lost time
  on several warm calls. See the 9–11 rows.
- holdout uses seed 587093 and 26 trials. The selected widths are 5–8 and
  12–16. On newly covered grids the production path uses stock at 9–11.
  Forced timings for those rejected widths remain in the file. The 5–16
  and 9–16 aggregates include the rejected widths for comparison with the
  original hypothesis. Use retained for the final scope.
- q8real is 16 Up nodes and q8chain is 83 Down + Up pairs. Eight distinct
  real weight sets repeat in distinct buffers. Activations and residuals
  are generated. Cold scrubs a 192 MiB buffer before the event and rotates
  weights. Warm replays a single address after a priming graph. Each pair
  of trials shuffles and reverses the order. Times are per node or pair.
- Use medians per arm, width and cache mode. fastest_us takes the minimum
  over stock, other existing MMA tile sizes, SIMT and wide where available
  for Up, or the unchanged stock pair for chain. W4, W8 and W16 force the
  packet outside its previous domain. They are reported separately from
  that control. Numbers above one favor W4. Shape summaries keep the
  affected grid and width combinations only. Raw samples include controls.
- Exact arms check complete bytes and guards. The paired replay also
  checks sampled represented inputs with an FP64 oracle. The event harness
  uses the unchanged device definitions from the product source. The graph
  probe checks actual host dispatch. No served requests were timed.
