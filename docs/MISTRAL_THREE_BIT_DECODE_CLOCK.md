# HQRPAIR1 versus SQ3A0001: matched batch-one decode

This systems pilot measures two already-scored Mistral-7B-v0.1 arms, not
a new quality selection. Use the other machine (WSL2/ext4, physical GPU 0).
Preserve the two representations, all 227 common tensors, GPU FP32 math,
and the original HARP-1904 stride. Admit common weights once; report their
resident bytes, not a cold model-load TTFT. No other model is downloaded.

Both arms get a 4 GiB no-swap guest memory scope and the same 16 GiB
PyTorch device allocator ceiling (not a driver-wide VRAM cap). Keep the
active KV on device. No persistent gate/up packet cache on either side.
Pay for actual aligned O_DIRECT input, integrity checks, host-to-device
copy, dequantization, all 32 blocks and host-visible next-token selection
inside each step. Validate that guest reads match the distinct pack
payloads; do not call the guest counter physical NAND traffic.

Primary matching: a 16-token prompt from existing calibration A, then
eight observed input tokens, one at a time with growing KV, batch one.
The same token histories are replayed on both arms; this is not free-running
chat. Check top-1, target logits and log normalizers against each arm's
earlier full-sequence score outside timing. No using either spent holdout.
Use one unmeasured graph warm-up per arm, then four matched requests in
alternating AB/BA order (different A rows). Report warm TTFT and median
and p95 inter-token step time; latency tail is descriptive at this scale.
No new family or deployment recommendation based on this pilot alone.

Before examining aggregate latency, register a self-fed check on two
other A rows (5 and 6), measured in AB/BA order following one unmeasured
request per arm. Start with the same first 16 tokens of each row, return
the argmax to the next GPU step and stop at EOS or nine produced tokens.
Check the first token against the archived full-sequence scores and
compare **every generated position** with a separate no-KV forward pass
over that arm's own resulting history. Require identical top-1 and
max absolute logit error <0.004. Divergent histories are allowed across
arms. No new quality sample or independent tail-latency claim.

## Matched history result

WSL2 guest ext4, RTX 4090 GPU 0, driver 610.88, PyTorch 2.7.1+cu126,
batch one; deterministic eager FP32, TF32 off, JIT execution optimization
disabled. This is an authenticated eager prototype, **not a fused kernel
or a comparison of the mathematically fastest implementations**.

| Per arm: four requests, 32 decode observations | Static 3-bit | HARP-1904 | HARP relative |
|---|---:|---:|---:|
| Ready-session prompt→first token, median | 1,497.9 ms | 2,277.4 ms | +52.0% |
| Decode, median | 1,502.5 ms | 2,255.9 ms | +50.1% |
| Decode, p95 (descriptive) | 1,552.9 ms | 2,336.8 ms | +50.5% |
| Guest O_DIRECT payload per step | 1,568 MiB | 1,596 MiB | +28 MiB |

HARP was faster in **0/4** paired first-token observations and **0/32**
paired decode observations. All top-1 decisions agreed with their own
archived references; the worst target-logit or log-normalizer difference
was 2.29e-5 across both arms including warm-up. Every measured process
read counter equaled its payload. One 448 MiB pair workspace, zero
persistent gate/up cache, common resident FP32 weights 13,934,542,848 B,
joint PyTorch reserved high-water mark 14,724,104,192 B. Guest cgroup
high-water mark 4,294,967,296 B (includes filesystem cache); no OOM/kill.
The initial complete-file verification and common tensor admission are
outside TTFT. No previously unseen data, process-cold TTFT or NAND claim.

### Reader diagnosis

To avoid attributing the difference to transfer volume alone, compare the
exact two physical read orders again without GPU inference, with the same
per-packet authentication and CPU materialization. After one warm pass
per arm, alternate AB/BA on four pairs. Separate wall time inside
`preadv` from the complete authenticated reader wall time; record actual
guest bytes and syscall counts. This standalone replay does not measure
GPU overlap and its differences are **not** additive attribution of model
latency.

| Reader-only per pass (median of four) | Static 3-bit | HARP-1904 |
|---|---:|---:|
| Authenticated reader, including staging copies | 1,230.9 ms | 1,588.1 ms |
| Time in the actual `preadv` calls | 368.2 ms | 676.4 ms |
| Direct reads | 448 | 2,352 |

HARP issued 448 base and 1,904 separate 256 KiB child reads. Static
issued one contiguous read for each eight-stripe group. At only 1.8%
more payload HARP spent an additional 308.1 ms in read syscalls in
this replay. Authentication and staging also cost both implementations.
Do not subtract the reader-only numbers from the full graph and call
the remainder GPU compute.

## Self-fed check

All four measured requests generated nine tokens (18 per arm). Each
greedy choice matched that arm's no-KV full-history argmax and the worst
absolute discrepancy across all 32,000 logits per position was 0.000161
or less. Static/HARP ready TTFT medians were 1,525.6/2,343.9 ms and
decode medians were 1,534.9/2,301.1 ms. The two prompts are functional
replication, not a large independent latency or language-quality sample.

**Decision:** at this operating point the fixed three-bit control is
better in calibration quality, guest payload and measured latency. The
selective-loading mechanism works; the evidence does not establish that
this dense configuration is advantageous or ready for another family.
Next isolate the cost of fragmented children: preserve the same bytes,
centers and selection, physically group the chosen siblings, compare with
the original HARP layout *and* SQ3A0001, and verify every layer and logit
before interpreting any change in time.

## Reproduce

Use fresh private output directories, GPU 0's UUID, `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
the pinned toolchain and a 4 GiB/no-swap systemd scope. Export absolute
paths: `G` original Q4_K_M GGUF, `L` libggml-base.so, `C` CRC library,
`B` HQRPAIR1 bank, `M` stride.bits, `S` SQ3A0001 bank (with quality
receipt), `T` fraction.pt, `I` calibration A inputs and `R` prior
HARP-1904 score directory. Add `src`, `scripts` and pinned gguf-py
to PYTHONPATH. For historical identities and byte prices see the
[static control](MISTRAL_STATIC_THREE_BIT_CONTROL.md).

- `python scripts/clock_three_bit_decode.py`: matched pilot; repeat in a
  different empty directory with `--self-fed` for live generation.
- `python scripts/audit_three_bit_decode_clock.py STUDY [--self-fed]`.
- `python scripts/diagnose_three_bit_reader.py` from a third private
  directory runs the isolated reader test.

WSL scratch study: `recover-q4.Aro0hB/parent-hist.Bh0Iql/paired-clock.zwjqN1`;
self-fed receipts under `self.2u12I5`. The WSL run used equivalent short
experiment modules and a separate in-place audit; the local entry point
consolidates those operations. Only the [receipt identities](evidence/mistral-three-bit-decode-clock.sha256)
are committed. No weights, prompt text, logit vectors, or scored histories.
