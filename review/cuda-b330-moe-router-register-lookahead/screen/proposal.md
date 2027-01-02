### Prefetch both operands in warp-private router registers

- **Regime.** The staged BF16 prompt router buffers all K activation
  values before its first MMA. For 256 experts, Qwen-scale short
  prompts expose only four 64-row CTAs per token tile.
- **Prediction.** One warp per 16 experts and eight tokens with
  both operands in registers should overlap X latency with weights.
  Expect at least 20% shorter isolated logits time below one wave
  with K divisible by 512, then regressions as X traffic increases.
  Try two, four or eight outstanding steps per turn, and one or two
  warps per CTA. Exclude routers also producing quantized X.
- **Controls.** Compare against the staged kernel and the dispatch
  when staging is disabled. Preserve the FP32 MMA order at all K,
  padded strides and partial last expert and token blocks.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
