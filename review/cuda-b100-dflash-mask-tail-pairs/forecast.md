Qwen3.8 27B and Qwen4/3.6 35B draft tail, after residual at 9b07340a9.
The stock mask-only BF16 pack has 512 threads, two or five BF16 pairs per
thread, and two CTA barriers. Preserve the 512-way input partition and
the pair and butterfly rounding order. Exchange the last barrier for
redundant warp-local final reductions (down + broadcast vs XOR). A
narrower CTA may also load 2 or 4 consecutive pairs per thread by
shrinking the reduction group to 16 or 8 lanes then combining the
independent register sums in exactly the original order. Compare
against unchanged stock and individual alternatives, all BF16 words
including anchor poison and adversarial scales, on 2048 and 5120.
Expect 5–15 % on short masks, risk extra loads or latency at 5120.
Do not enable on an unsupported shape. Compare cache sensitivity too.
