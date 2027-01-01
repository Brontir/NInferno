## Assign the Qwen4 PLE commit planes to cooperating warps

The text executor commits a chain with null parents. Every thread walks
nine rows and the one updating token history can also walk the ancestors.
For a chain all addresses follow directly from the accepted tip. Try
either one or three or nine warps per group and load all old values
before writing any state. Use the same slot pitch and leave trees on the
existing path. Compare against both stock and simple chain specialization,
including rejected tips, long and short chains and every allowed history
size. Expect 5 to 20% for active calls at 8192 channels. Verify entire
buffers against a host reference, including aliases into previous state.
