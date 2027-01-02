### Prepare DFlash2 quantized selector suffixes before choosing a predecessor

- **Regime.** Direct DFlash2 two to four step selector paths in matched Q8 and GGML Q4_0
  codebooks, from one to eight requests. One-step calls are controls.
- **Counted law.** The direct selector already batches BF16 successor reads for short walks.
  With fixed quantization, overlap all successor lookups, decodes and hidden reads before
  selecting the first rank. Defer only predecessor decoding to the path. Preserve the FP32 dot
  product and draw order and avoid lattice allocation.
- **Prediction.** Expect more than twenty percent at three or four steps. Check occupancy and
  register pressure on small and full batches.
- **Check.** Compare all ids and all sixteen probabilities per column bitwise with direct
  selection. Independently decode the books on CPU for greedy transitions and probability
  normalization. Cover soft capping, bias, noise, ties, different batch sizes and output guards.
  Require exact results and a conservative gain of 5% across the primary grid on at least two
  GPUs. Reject repeatable control regressions above 2% in the aggregate. Report slower cells and
  controls separately.
