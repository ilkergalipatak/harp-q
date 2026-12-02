# Mistral under a whole-graph allocator limit

Use only the existing WSL2 GPU 0 study. Does streaming all 160 shared
projection matrices, as well as the 64 gate/up matrices, preserve the
sealed high-policy graph under a 2,560 MiB PyTorch allocator limit?
No new model, other GPU, or new evaluation windows. No quality promotion.

Freeze these controls before comparing the clocks:

- Full Mistral-7B-v0.1, all 32 blocks; leave 67 vocabulary/norm tensors
  in FP32. Active KV never leaves the device for execution. For evidence
  only, hash the scores and KV **after** each timed forward. Stream from
  WSL ext4 using direct reads; guest I/O counts are not NAND writes/reads.
- GPU qualification: compare every one of the 227 common tensors to
  the independent native/vendor FP32 digest; undo HF rotary ordering
  for the hash. Only the fixed 67 may be resident during the serving run.
  The other 160 expand into the existing gate workspace on the same stream.
- Two fresh 4 GiB/no-swap scopes; reject a 2,561 MiB Torch allocation
  before loading the model. Original high endpoint at every position,
  with 0 → 210 → 0 MiB retained. Warm history 4 in each; measure original
  rows 0–3 in batch one, 16-token prefill and eight teacher-forced decode
  steps. Compare all 54 score and KV signatures to the original high
  receipts; charge recurring direct I/O per measured forward.
- External control: pinned b6000 Q4_K_M, 14/33 layers on GPU (the
  previously registered partial offload), same four rows, in two orders
  and fresh 4 GiB/no-swap scopes. Report the first eight single-token
  decode intervals per row; require complete finite scores and per-row
  repeated-score identity. Report both rounds. No cold-TTFT claim.
- Compare total GPU use against a **sampled** 2,560 MiB board threshold
  with a 100 ms poll. Report a failure if exceeded; do not adjust the
  threshold afterwards. This is not a hard board limit on either engine:
  the hard Torch allocation test does not constrain llama.cpp/driver
  memory. WSL is not a substitute for a native hard-cap experiment.
