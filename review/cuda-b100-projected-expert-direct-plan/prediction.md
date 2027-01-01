### Let the wide short planner consume projected BF16 scores in place

Forecast from 1bf0bcb3b before code. The exact NemoChonk 95B
profile takes invariant_plan, no GateUp R8 activation quantization.
Its E512 K10 short calls up to T12 widen 2 KiB of FP32 logits per
token in a projected_router kernel before a second launch reads
them. The stable router and planning work already both fit in one
CTA. Test widening at the point of use, with and without staging
all sigmoid scores across the CTA. Keep the existing exact order
checks, fallbacks and job plan, including all tickets. A staged
arm could distribute a warp's sixteen dependent sigmoid values
among the otherwise idle warps for a 1 to 4 token decode.
Test against shipped two launches and the stock selection alone.
Require bit identical ids, weights, planner and guard words. Include
ties, malformed logits, PDL on supported devices, expert scales and
native held-out routing biases. Expect a 10 to 30 percent gain
over the two launches at T1 to T8, less at T9 through T12.
The regular or already-quantizing router remains unaffected.
