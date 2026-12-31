# Recheck of #2433 and #2434 on the common prompt kernel

The first attention proposals measured a previous prompt engine. This
packet repeats both on #2437, commit 6a3f5211afb4ed2c7f1b57866138cbff82d4e831.
The new FP16 accumulation path changes the result of the **performance**
decision. The proposed port retains the query length bound, scaling,
rounding, products, key cuts, workspace, masks and merge of that commit.

## Reproduce

Run `python3 verify.py > fresh.csv` and `cmp cells.csv fresh.csv` at this
directory with Python 3.10+ and the standard library. Run the scripts in
the two subdirectories to reproduce their respective per-arm tables.
Check the full archive using `sha256sum -c SHA256SUMS`. For GPU testing use
Linux with nvcc 12.8.93, Bash and a host C++ compiler. Unpack each kit
in its own empty directory. Example for SM89, substitute 86 or 120a
on the other tested builds.

~~~sh
for codec in int8 fp8
do
    mkdir "rerun-$codec"
    tar xzf "$codec/kit.tgz" -C "rerun-$codec"
    (cd "rerun-$codec" && bash run.sh 89 9 22857 >run.csv 2>test.log)
done
~~~

Both harnesses run the production launch code with synthetic queries,
shuffled pages, masks and values. CUDA graphs repeat a call two or four
times. Each trial randomizes all three arms, then reverses the order.
Divide by repetitions, average each arm's two samples, then divide the
current and best control times by C within that trial. Use medians of
nine paired ratios and geometric means across shapes. Time columns
are geometric means of the independently computed medians. A speed
ratio can differ from a ratio of time columns.

A is #2437 as submitted, C the ported proposal forced on all tested
devices. B is an alternate V scale reduction for INT8 or a native Q
maximum alone for FP8. Best is the faster of A and B in each trial.
Parallel means no swept columns. All results including the rejected
pre-Blackwell FP8 changes are in the tables. The guards in the
recommended port have no effect on the timing harness.

## Integration choices

Unpack `overlays.tgz` outside a clean checkout at 6a3f5211a. Apply
`git apply --index /path/to/int8.patch` or `git apply --index /path/to/fp8.patch`
independently. Both patches apply together. Do not first cherry-pick
the original #2433 or #2434 commits onto this new base. These patches
contain the kernel edits only.

- INT8 remains beneficial on all five boards. 839/840 cells improved
  over A. The exception was 0.9989x on the 4090. Against the stronger
  control the geometric mean was 1.0573x, with 336 at or above 1.05
  and six below parity. Long sweeps benefit less than parallel launches.
- FP8 loses up to 7.8% with the new half sums on Ada. Forced on 3090
  and 4090, C lost 17 of 304 against A. Keep A on that arithmetic.
  On the build path without half sums the candidate improves all
  456 cells over A, GM 1.0602x. The strongest comparison across
  all 456 is only 1.0458x. For parallel launches it is 1.0593x.
  173/254 parallel cells clear 5% against the best control.
- The FP8 patch uses the same compile-time feature that sets
  kFp8PromptHalfSums. The selected expressions were compared to C
  in the non-half-sum build and A in the others after stripping
  whitespace. This is a conservative selection after measuring
  all five boards. A new architecture is still a holdout.

The two launchers made 2,000 INT8 and 1,680 FP8 byte comparisons of all
output and guard words. Raw-domain checks include all BF16 query patterns,
INT8 scale patterns and 16,777,216 FP8 code/scale combinations. No generation
or served inference measurements are included.
