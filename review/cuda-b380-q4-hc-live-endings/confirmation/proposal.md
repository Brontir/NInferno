### Evaluate only terminal columns of the Qwen4 live prompt head

- **Regime.** Qwen4-35B-A3B finalizing text prefill, SM120, Q8 head and
  FP16 residuals, no feature tap. Keep at least one real output. Single
  and joint calls of 512–4,096 tokens, 1–8 requested head columns. The
  existing unfinished-head path does not apply because logits are due.
- **Law.** The Q8 HC form preserves per-column arithmetic over changes
  in width. Compact the selected residual, block and logit columns,
  evaluate the normal Q8 head at compact width and scatter only the
  requested BF16 rows. Fuse one transfer with the export of every
  full-width BF16 residual, keeping the intermediate FP16 rounding.
  Preserve the selected original indices, including ragged finalizers.
- **Prediction.** 3–9× on the final HC and its residual export versus
  the complete Q8 head, with an extra transfer for nonuniform indices.
- **Acceptance.** Use the actual Q8 head tensors, current full mix and
  carry as baseline. Every requested output byte must match and every
  carried byte must match both the baseline and an independent scalar
  oracle. Protect unused output columns. Include counts 1–8, both edges,
  interior subsets and smaller controls. Require 1.05× or better paired
  geometric mean on the entire target grid and investigate every loss.
