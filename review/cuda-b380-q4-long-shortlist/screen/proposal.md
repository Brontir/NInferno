### Filter long QSA score planes into a stable shortlist before selection

- **Regime.** Qwen4 long-context scores, at most eight rows per selection
  tile, 65,536 to 262,143 pools, SM120. This covers 256 Ki to 1 Mi tokens,
  subject to the artifact, KV format and memory budget. No such gap row.
- **Law.** A 1,024-thread CTA scans the entire score row several times
  with shared-memory atomics. Derive a monotone 128-bin histogram for each
  group of 4,096 pools instead. The mask allocation already has one word
  per 32 pools. A row CTA finds the bin of rank 512, then the original
  pool-ordered indices in that bin and all higher bins can be gathered in
  parallel. At most 1,024 candidates go to the exact radix step. Otherwise
  keep the complete selector. No change to ordering, scores or workspace.
- **Prediction.** 1.5–5× over complete streaming selection on generated
  four-head ReLU sums. Extra launches cost time on short live prefixes,
  constant inputs and concentrated distributions. Measure those too.
- **Acceptance.** Compare full output words with stock and independent
  partial sorting on RTX 5090. Require ≥1.05× paired geometric mean over
  all target lengths and widths for independent four-head sums. Test
  concentrated, repeated and all-zero controls. Keep the score kernel
  outside both arms. No claim for contexts the model cannot serve.
