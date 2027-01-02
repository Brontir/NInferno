### Give the two NVFP4 first-term scales separate lanes in the tiled dense pack

- **Regime.** The paired-row activation pack for the wide dense tile on SM120a compares
  two possible first scales, each with a separate residual and a choice of two second
  scales. Every thread evaluates all four outcomes in order. Even a padding CTA does two
  warp reductions and a barrier before zeroing its tiled scales.
- **Prediction.** Split each live group between two adjacent lanes up to 4,096 columns.
  A shuffle of the two error totals suffices. One winning lane writes both interleaved rows.
  A padding CTA clears its scales directly. Compare with serial search over resident groups
  and with just clearing the padded rows. At K up to 4,096 expect a 15% gain on short prompts
  and a 5% gain beyond 512. Include the 128- and 256-token scale layouts. Test wider rows
  with just one lane per live group.
- **Acceptance.** Require at least 1.05x geometric mean against the faster of two production
  controls across two or more boards. Require byte identity on live codes, all tiled scales
  and inverse factors, with guard checks for untouched areas, strided and nonfinite rows
  and independent scalar reference on finite activations. Confirm on another seed. Report
  each loss. Time only the activation preparation.

- **Revised plan after screening.** Separate lanes for competing scales regressed at K=4,096.
  Clearing just the tail was flat. Use one thread per complete group of sixteen instead.
  Give the padded tiles one store per scale and skip their reduction. Use up to 512 threads
  per CTA for the 8,192-wide limit. Check both sides of 4,096 and 8,192 as well as ragged
  tiles, shared expert dimensions and a separate seed. Count every activated shape.
- **Occupancy limit.** The 512-thread CTA lost up to 25% at K=8,192. At 73 registers per
  thread it fits one block per 65,536-register SM. Keep the two-scan path past 384 threads,
  allowing two blocks on a SM. Test K=6,144 and K=6,208, plus the screened widths and a
  fresh seed on both scale orders. Keep the 512-thread data in the record.
