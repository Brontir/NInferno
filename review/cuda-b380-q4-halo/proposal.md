### Run Qwen4 GDN prompt convolution across interior checkpoints

- **Regime.** Qwen4-35B-A3B checkpoint prefill on RTX 5090, BF16
  split Q/K/V with 8192 source channels. The pending independent-row
  convolution rejects any interior state boundary. At least one real
  capture must be present. No map cell exists for the call sequence.
- **Law.** A convolution checkpoint is just the latest three *raw*
  inputs at that stop. It never needs a preceding checkpoint's output.
  Let CTAs take adjacent strips with three left neighbours, so a temporal
  tile can straddle any cut. Publish every cut directly from its owner's
  initial history and original inputs. Only the first tile reads or writes
  mutable history so an exactly in-place first destination is safe.
  For four clients and two cuts each, eight launches become one.
- **Prediction.** 0.13–0.40 of existing time for four through eight
  clients with 1–32 columns per piece. Include one and two clients
  as controls. Compare the forced batched short-kernel extension at
  every eligible piece width as well. Require >=1.05x aggregate with
  every output and snapshot byte matching serial and a separate
  FP64 four-tap check. Include aliasing and noncontiguous state slots.

