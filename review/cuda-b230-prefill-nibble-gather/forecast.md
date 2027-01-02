### Use shared signed and asymmetric nibble packets on full prefill waves

- **Regime.** Q4 G64, Q5 G64 and U4 G32, G64 and G128, 2048 through 6144 features, 1048576 or
  more outputs.
- **Counted law.** A four-byte word holds eight low nibbles. A compile-time codec chooses the
  sign bit or group zero point, and the optional Q5 sign plane. Recover exact pair differences
  at 1024 in half precision and scale in FP32. Preliminary 256-block dispatch was marginal on
  wider cards. Keep at least 1024 blocks for concurrent row reads on current high-SM parts.
- **Prediction.** Expect 8 to 22% less time per full gather. Inspect every format and compare 64
  and 128 thread schedules on repeated and scattered rows.
- **Check.** Check outputs against stock and a host scalar byte-plane decoder. Include short,
  repeated and offset controls, ids and guards. Require exact results and a conservative gain of
  5% across the primary grid on at least two GPUs. Reject repeatable control regressions above
  2% in the aggregate. Report slower cells and controls separately.
