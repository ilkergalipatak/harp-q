# Mistral compact missing-tail decoder: real incremental qualification

Freeze before new forwards. Use only qlang training row 0 (no outcome-
based choice). First 16 input IDs as one prefill, 48 sequential
teacher-forced decode steps, then four single-position forwards consuming
the previous argmax. Ordinary and learned use the same W6 gates, W8
attention, up 59/448 and down 112/224, learned table frozen from even
weights, unchanged MC1 upper values. Freeze capacities: WSL2 GPU 0,
2 GiB/no-swap host, 1,728 MiB CUDA allocator; deduct 8 MiB from both
weight pools for the new pinned/device staging and startup table.

Build opt-in sidecars from every authenticated source chain, exactly 32
files, not an alternate weight fit. Compare layers 0 and 1 with existing
sealed sidecars. Expose to serving only the mandatory down stages,
authenticated sidecars, regular gate/attention prefixes and grouped up
pack. Do not expose full down upper frames, BF16 projections, the array of
target IDs or the publication reserve. No new downloads.

Require 224 ordered projections per forward; CUDA KV throughout (64
tensors, advancing length); checked exact selected extents and prefix
file/H2D charges at every call; charge one 4096 B startup table per
arm (identity for ordinary). Separately record row, up, down and
resident-cache charges. Both may request different IDs but the same
quota. For each of 64 matched positions compare next-target NLL with
the already sealed independent full-frame qlang dense row in its own
arm. Suffix qualification threshold: mean absolute NLL difference
≤0.03 and maximum ≤0.15 nats. Never force dense routes to pass.
One trajectory cannot show general language improvement. Forward wall
times include validation and single-arm order: descriptive only, not
a calibrated speed comparison. Count actual O_DIRECT successes, not
physical NAND activity or inferred PCIe bandwidth.

Secondary arithmetic check (frozen before opening first-run scores):
for each finished arm replay its 68 actual input IDs and complete packet
decisions through ordinary FP32 matrix multiplication, reconstructing
from the original complete frames, never from the sparse reader. Include
the four self-fed positions. Expect max per-position RMS logit error
≤0.01 and the same top prediction at each free step; report any exception.
Also compare the replay's own proposed addresses to the supplied
addresses (descriptive, no forcing in the serving worker). This conditional
test isolates arithmetic and cannot replace the natural-route primary.

If both arms pass these checks, add a descriptive same-cap comparator
on the identical 16+48+4 schedule: full final down stage through the
qualified fused full-MC1 operator; no down-sidecar reads or table upload.
Keep up quota, gates, attention, embedding and both cache sizes fixed;
derive slots anew for the larger down payloads. Count actual warm and
cold bytes (not traffic projected from deleting half a matrix). Compare
NLL only on the matched 64 targets. One fixed-order run per arm is
not a crossover speed result or an external Q4 comparison.

## Observed on Windows/WSL2, RTX 4090 GPU 0

All three serving arms completed 53 full forwards each: batch one,
16-token prompt, 48 single-token matched targets and four genuinely
self-fed steps. All 224 projections ran in order on every forward;
all 64 KV tensors stayed on CUDA through length 68. The two selective
workers had no complete upper down frames, target panel or reference
logits mounted. They each requested 243,712 down bodies in total. The
32 sidecars (470,155,264 B on disk) cover 7,168 source-verified 64 KiB
bodies; they are an additional representation, not free storage. The
extra table costs 4,096 B at startup in each selective arm (identity
for ordinary), zero in full. Shared startup common to all three:
262,676,480 B from file, 525,352,960 B on device, separate from the
per-forward bills below.

| Measured quantity | Full down upper | Selective, ordinary | Selective, learned |
|---|---:|---:|---:|
| 16-token prefill: file / weight+embedding H2D (B) | 6,386,483,200 / 6,258,032,640 | 9,676,914,688 / 9,548,464,128 | same |
| Warm decode: file / weight+embedding H2D per token (B) | 3,975,749,632 / 4,281,999,360 | 3,737,067,520 / 4,047,249,408 | same |
| Prefill wall (s), one observation | 10.64 | 22.67 | 22.70 |
| Decode mean / p95 (s), 48 matched steps | 2.074 / 2.184 | 3.108 / 3.137 | 3.122 / 3.152 |
| Mean matched suffix NLL (nats) | 2.582163 | 2.591255 | 2.579276 |
| PyTorch peak reserved / host cgroup peak (B) | 1,719,664,640 / 2,009,751,552 | 1,719,664,640 / 2,147,483,648 | same |

Actual warm savings relative to full are 238,682,112 B (6.00%) from
file and 234,749,952 B (5.48%) H2D, **not 50% of the model**. Even
including the expensive first prompt, the 68-input history used 4.28%
less file data and 3.90% less weight H2D. On this trace neither selective
arm was faster. The learned arm's prefill used 51.52% more file bytes
than full; its mean warm wall was 50.56% higher. The two implementations
use different kernels. The learned worker made about 1,835 separate down
read ranges per warm step including catalogs (range 1,779–1,910).
This motivates an I/O test; it does **not** attribute all the slowdown
to the SSD. Times include validation, a synchronous output copy and
the rest of the forward. WSL2 Ubuntu 26.04/ext4, kernel 6.6.87.2,
Windows driver 610.88, PyTorch 2.7.1+cu126 (CUDA runtime 12.6), SM89;
one fixed-order history per arm, no separate timed warmup or controlled
replicates. The other local CPU validation jobs were not isolated for a
speed study. Host hit its hard limit without OOM or swap in both
selective runs. CUDA reserve is not total process or board VRAM.

**Fidelity.** Against the independent *natural-route*, full-frame
implementation in each arm, suffix mean/max absolute NLL errors were
0.00000773/0.00003062 nats (ordinary) and 0.00110248/0.00822388
(learned): both pass. A separate FP32 computation conditioned on the
actual routes matched the top prediction on 68/68 positions in each
arm, including 4/4 self-fed; largest per-position logit RMS was
0.00004103 and 0.00005648. Recomputing rather than prescribing the
reference's suggested ranking replaced zero down bands in either arm,
zero up bands in ordinary and one of 128,384 up bands in learned.
All three serving arms predicted the same four free outputs
([2560, 486, 272, 14547]). On the single preselected training row
learned suffix PPL was 1.191% below ordinary and 0.288% below full.
This is a functional check, **not** independent quality evidence or a
Pareto win; it does not reverse the failed external quality margins
of the [earlier candidate](MISTRAL_MC1_DECODE_HISTORY.md).

**Next engineering gate.** For the already-ready prompt, measure one
coalesced read per selected contiguous range of the joint down-band set
and one transfer per unique body, retaining a different mask for every
position. The observed ordinary/learned masks require 7,160/7,159 of
7,168 possible bands over all layers. The learned down-only prefill
would go from 3,764,387,840 to 469,565,440 file B (H2D: 3,760,193,536
to 471,269,376 B including 512 row maps). This is a trace projection,
not measured GPU traffic. Do not assume a 224-band staging buffer fits
an existing 112-band budget: charge all additional buffers, or split
staging within that cap. Compare logits and bytes before claiming speed.
For decode, test queued direct reads against the identical sealed masks
and costs; measure I/O, authentication, copies and compute separately
before a counterbalanced independent wall comparison. Do not use any
future token's mask or the 67-document reserve for either optimization.

Prospective first GPU gate: learned arm, same 16 known prompt IDs only,
32 layers and 64 CUDA KV tensors through length 16. Upload the union's
bodies in at most two chunks of 112 bands through the unchanged pinned
lane, then one 4 KiB row map per token on the same CUDA stream. Permit a
7 MiB larger device staging allocation, **no change** to either weight
pool or to the host and CUDA allocator limits. Require all 512,000
FP32 logits bitwise identical to the previous learned prompt, identical
natural ranks (both up and down), exact distinct file ranges, per-copy
source/destination/size, and equality to the projected bills. No timing
threshold, no future IDs, no new decode or quality claim from this test.

### Joint prompt GPU result

Passed on the same WSL GPU 0 and boot, in a fresh network-isolated
2 GiB/no-swap scope. Only the 16 prompt IDs were supplied. Against the
prior learned prompt, all 512,000 FP32 logits, all 512 up routes and all
512 down routes were **byte-identical**. Selected bodies were actually
read by O_DIRECT, authenticated and transferred, not merely counted from
a trace. The 32 layers needed 7,159 distinct bodies out of 7,168. There
were 73 direct down ranges (including catalogs), 64 body copies through
the 7,344,128 B pinned lane, and 512 distinct 4 KiB map uploads. The
device staging buffer was 14,684,160 B (+7 MiB); neither weight pool
changed. Host peak 2,036,064,256 B, CUDA reserved peak 1,709,178,880 B
in this prompt-only process; do not compare that peak to 68-step maxima.

| 16-position prefill | Serial learned | Shared learned | Full down upper |
|---|---:|---:|---:|
| Down optional file / H2D (B, sidecar paths) | 3,764,387,840 / 3,760,193,536 | 469,565,440 / 471,269,376 | — (part of full prefix) |
| All counted file bytes | 9,676,914,688 | 6,382,092,288 | 6,386,483,200 |
| All weight+embedding H2D bytes | 9,548,464,128 | 6,259,539,968 | 6,258,032,640 |
| Single forward wall (s) | 22.697 | 10.951 | 10.643 |

The two projected down bills were recovered exactly. Whole prompt file
bytes fell **34.05%** and H2D **34.44%** against serial selection. Relative
to full upper the new prompt used 0.069% fewer file bytes but 0.024% more
H2D: reuse removes duplicate reads, it does not halve a whole prompt's
weights. The single wall observation is close to full, not a replicated
timing superiority result. No decode was run in the joint arm. Do not
splice this prompt time to another process's decode time as an observed
end-to-end run.

WSL `prompt-union-v1/verified.json` and the independent Mac replay were
byte-identical. Run `scripts/audit_fallback_prompt_union.py HISTORY_ROOT
UNION_RUN UNION_RECEIPT_SHA`. Unit inventory at this point: 1,515 in
both OS environments, 35/26 platform skips (Mac/WSL), no failures. Next
is **width-one decode**: test whether queued contiguous ranges can reduce
the serial-path overhead at fixed masks and byte bills, separate from this
prefill result; retain an all-upper and a serial selected control.

### Recovery

Under WSL `deployment32-v1/down-fallback-v1/full-history-v1`,
`bands-v2/catalog.json` is the completed catalog. The earlier `bands/`
has no sealed catalog: the first builder used a non-callable size field
as a function after layer 0. No evidence depends on the partial output.
The source archives, receipts and output arrays have [pinned
SHA-256s](evidence/mistral-fallback-history.sha256). No weights or
logit arrays are tracked in Git. After obtaining the pinned records:

```sh
export PYTHONPATH=src:scripts
python scripts/audit_fallback_history.py "$E/runs" "$DENSE" "$MANIFEST" "$PANEL" "$ORD" "$LEARN"
python scripts/audit_fallback_reference.py "$E" "$MATCHED" "$REF_ORD" "$REF_LEARN"
python scripts/compare_full_fallback_history.py "$E/runs" "$E/matched.json" "$MANIFEST" "$PANEL" "$MATCHED" "$FULL"
```

`DENSE` is the prior `down-fallback-v1/run`, `MANIFEST` the original
packet manifest and `PANEL` the qlang fit array. The positional hash
arguments refer to the corresponding JSON receipts. Mac recovered
`matched.json`, `reference-replay.json` and `full-comparison.json`
**byte for byte** from the WSL arrays and pinned inputs; not a Mac
timing result. Final CPU suite inventory: 1,514 tests, 35 explicit Mac
skips and 26 WSL skips, no failures; Mac CPU native CTest had no failures.
