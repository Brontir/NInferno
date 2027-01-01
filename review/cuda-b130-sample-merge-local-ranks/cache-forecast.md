## Keep BF16 winner ids on chip during the rank merge

The 32-bit rank merge saves shared-memory traffic but needs a global gather
on the critical path at each of the two restores. Write inverted ids once to
the unused part of scratch plus 512 bytes and recover the original high word
from the score sign. The first existing barrier covers publication. Also try
dropping the per-key validity select by checking the high word only when a
winner is restored. Ordered BF16 values have nonzero high words, even at
minus infinity. Estimate 2 to 7% over the local rank implementation if winner
reload latency dominates, retain the simpler rank version if the extra
stores cost more. Compare at both widths, include narrow and wide GPUs.
