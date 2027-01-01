### Bound a short list of wide per-lane ranks with a complete check

After the cooperative exponentials failed to clear five percent on
Ampere and Ada, target the longer recurrence instead. At E512 K10
the shipped softmax selector removes one winner among all sixteen
keys per lane per round. Keep only the best two to four packed
keys per lane and pop just that head. Each lane remembers the last
key it popped. Compare every unpopped full key against the final
selection boundary, including the inverse expert id on equal ranks.
Require ordered full keys. Fall back on an unproven answer.

At K10 and roughly uniform lanes, a lane carrying four of the ten
real winners is uncommon. Expect fewer dependencies per round and
6 to 20 percent faster selection with three or four retained keys.
The two-key option may drop below baseline on concentrated rows.
Test ties, NaN and boundary experts. Compare against the actual
unmodified selection, and against compiling out the sigmoid branch.
