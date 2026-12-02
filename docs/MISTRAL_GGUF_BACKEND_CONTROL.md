# Mistral: same-weight control and reciprocal role substitutions

Development panel A only. No new checkpoint, held-out text, format or
serving policy. This asks where to spend the *next* progressive packet,
not whether a fully decoded GGUF fits the serving budget.

## Qualify the counterfactual first

On one WSL2 RTX 4090 (physical GPU 0), reuse the exact 4,368,439,488-byte
Q4_K_M from llama.cpp b6000, commit 4762ad7. Check the SHA of the whole
file and libggml-base before native decoding. Decode one stripe at a time;
compare **every** Q4_K/Q6_K weight after native C and independent gguf-py
FP32 decoding; read the finite F32 norms directly. All 291 tensors are
covered: 193 Q4_K, 33 Q6_K, 65 F32; 7,241,732,096 total parameters. Undo
the GGUF rotary row interleave separately inside 32 query and 8 KV heads.
The graph is the incumbent's eager Transformers Mistral in deterministic
Torch 2.7.1+cu126 FP32 with TF32 off, including the real embeddings,
normalizations and LM head. Release each decoder block's expanded projection
weights before the next. This is a quality oracle, **not** a timed JIT worker.

64 pre-existing independent histories × 64 positions, teacher forced, no
KV caching. The separate auditor scores positions 16–63 (3,072 targets).
Only the 64 input IDs per history are visible inside the offline worker;
the 65th ID and external scores are not mounted. Isolated 4 GiB *host*
memory cgroups, no swap; this is not a 4 GiB VRAM claim.

Before scoring, require absolute relative PPL difference ≤0.25%, top-1
agreement ≥98%, mean absolute target NLL difference ≤0.04 nats and p95
≤0.12 nats. Compare the same GGUF in both graphs:

|Control on A|PPL|
|---|---:|
|External llama.cpp CUDA Q4_K_M|11.68322|
|Same complete GGUF decoded on the HARP-Q math graph|11.66360|
|Incumbent HARP-Q on that graph|12.02804|

**Qualified, not identical**: −0.1680% relative PPL; 3,027/3,072 top-1
matches (98.54%); mean/p95 absolute NLL difference 0.02473/0.08779 nats.
The matched-backend incumbent gap is **+3.1246%** (one-sided paired
upper 95% +4.6348%); changing arithmetic does not explain it away.

## Intervene in both directions

The first factorial changes the source of (auxiliary, attention, FFN) tensor
groups independently. Auxiliary includes both embeddings/head and all norms.
All 8 combinations run at every layer on the same histories. A second
factorial fixes incumbent auxiliary/attention and changes (gate, up, down).
Each bit is 0 for the full conventional endpoint, 1 for the incumbent.
When HARP down is used, it selects from the **actual** intervened gate/up
activations; no ranks from a different trajectory are reused.

Both endpoints of each factorial must replay *every saved value* of the
independent controls (known-target logits, final full vocabulary, top-1 and
log-normalizers). These hybrid projections are deliberately not byte-matched
deployable candidates. Effects are paired per-history NLL averaged over the
48 positions; exact three-factor Shapley values distribute interactions and
sum to the endpoint difference. Percent shares are not additive in PPL.
Bootstrap intervals resample whole histories, not individual tokens.

|Group|Switch Q → H, all others Q (nats)|Switch Q → H, all others H (nats)|Shapley NLL [two-sided 95%]|
|---|---:|---:|---:|
|Auxiliary|−0.00074|−0.00062|−0.00065 [−0.00229, 0.00093]|
|Attention|0.00603|0.00178|0.00393 [−0.00084, 0.00871]|
|FFN|0.02975|0.02517|0.02749 [0.01072, 0.04473]|

On A, FFN contributes 89.3% of the measured 0.03077 nats/token endpoint
gap after distributing interactions. Keeping the incumbent attention and
auxiliary but replacing all FFNs gives 11.72909 rather than 12.02804 PPL.
This is not an accuracy result for a new equal-budget HARP-Q model.

|FFN group, with incumbent attention and auxiliary|Q → H, other FFN groups Q|Q → H, others H|Shapley NLL [two-sided 95%]|
|---|---:|---:|---:|
|Gate|−0.00435|−0.00547|−0.00469 [−0.00928, 0.00002]|
|Up|0.02545|0.02689|0.02639 [0.01501, 0.03820]|
|Down|0.00095|0.00555|0.00347 [−0.00443, 0.01150]|

Replacing **only up** in the otherwise unchanged HARP graph yields
**11.70898** instead of **12.02804**. Conversely, introducing HARP up into
an otherwise conventional FFN raises PPL from 11.72909 to 12.03138.
Up is unfavorable in all four backgrounds. Gate partly compensates in
this decomposition, so an up contribution may exceed the *net* FFN gap.
Intervals are conditional on this exploratory panel, not new-model evidence.
These are two different factorials, not a single additive decomposition
across five groups. Under a fixed byte budget, substituting Q4 on only
the 20 *purchased* groups [did not help](MISTRAL_Q4_ENDPOINT_PRICE.md);
unpaid groups are the promising target, not simply a stronger W4 leaf.

**Next experiment:** test an unpaid-only up correction distilled against
the *qualified conventional model's logits*, not another local weight-SSE
fit. Freeze incumbent requests and routing rule (reroute on current
activations), unchanged W4 endpoints and frame count. Fit on existing
disjoint calibration histories only; reject on independent calibration
histories before touching A if teacher KL does not improve or serialized
parent bytes exceed the available padding. Include zero-correction and
equal-size local-reconstruction controls. Any positive result still needs
full model quality versus stock/external, honest descriptor and resident
byte charges, verified fallback and a measured JIT worker. No C/E,
latency, model-family or publication promotion in this study.

## Reproduction and evidence

Run in separate fresh scopes and new output paths; the factorial auditors
compare against the recorded independent endpoints. Let `r` be the
WSL preflight root and `d=$r/mistral-refinement-regret-v1`:

```sh
bash scripts/run_gguf_control_wsl.sh "$r" "$d" "$d/gguf-control-v1"
bash scripts/run_gguf_control_wsl.sh "$r" "$d" "$d/gguf-factorial-v1" factorial
bash scripts/run_gguf_control_wsl.sh "$r" "$d" "$d/gguf-ffn-v1" ffn
ref=("$d/gguf-control-v1" "$d/regret-q4" "$d/reuse-screen" "$r/mistral-conditional-up-v1/panel")
PYTHONPATH=src:scripts python scripts/audit_gguf_control.py "${ref[@]}" "$fresh_control"
PYTHONPATH=src:scripts python scripts/audit_gguf_factorial.py "$d/gguf-factorial-v1" "${ref[@]}" "$fresh_main"
PYTHONPATH=src:scripts python scripts/audit_gguf_factorial.py "$d/gguf-ffn-v1" "${ref[@]}" "$fresh_ffn" --parent "$d/gguf-factorial-v1"
```

The [ledger](evidence/mistral-gguf-control.sha256) binds all 17 compact
prediction files, receipts, worker logs, three reports and final WSL test
log. Private model-free archive SHA-256:
`704ad464a4ddf953be191d93c89009cb29e7a103a279b524818eab781e6cf183`.
Independent Mac recomputation agreed on every decision/count and within
1.8e−15 on all numeric results. Neither CPU timing nor VRAM reserved by
these diagnostic graphs is a deployment benchmark.
