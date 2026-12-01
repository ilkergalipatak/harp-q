# Does the frozen development result survive incremental execution?

Numerical deployment check only. Freeze rows **0 and 32** (first of each
contiguous half) of the existing 64-window PROMPT_DEV, irrespective of
their individual scores. No new data or reserve. Run ordinary then learned
on row 0 and learned then ordinary on row 32. Same union prompt, depth-64
body queue, W6 gates, budgets, packet policy, private scope and GPU 0.
Both arms upload one 4 KiB table; ordinary uploads identity. No checkpoint
projection, future target array, dense reference or Q4 results mounted
in the worker. Supply only the 64 input IDs: 16-token prompt then 48
width-one teacher-forced steps with GPU KV. Auditor consumes the 65th ID.

Reconstruct all ordered base sources, up and down reads, union maps,
native SQE/CQEs, actual H2D and NLL on the 64 targets in every history.
Require each arm/row's suffix NLL mean absolute difference ≤0.03 and
maximum ≤0.15 nats vs its own independent full-frame oracle. Predeclare
a paired-effect fidelity threshold: absolute difference between the
physical and dense pooled learned-minus-ordinary suffix NLL ≤0.003 nats.
Report the two individual and pooled PPL changes including same-ID Q4_K_M,
even if unfavorable. Do not require either chosen row to improve and do
not calculate a population interval from two rows. No throughput claim.

## Completed on WSL GPU 0

Windows/WSL2, ext4, RTX 4090, driver 610.88. Four serial batch-one
Mistral-7B-v0.1 histories in separate 2 GiB/no-swap host scopes. In each,
16 inputs were prefetched together; 48 width-one forwards retained CUDA
KV. This is teacher forcing, not four free-generated continuations.

| Frozen development row | Streamed learned vs ordinary suffix PPL | Streamed ordinary vs Q4_K_M | Streamed learned vs Q4_K_M |
|---|---:|---:|---:|
| 0 | +0.055% | +2.638% | +2.695% |
| 32 | +0.253% | −3.346% | −3.101% |
| Pooled over 96 targets | **+0.154%** | −0.399% | −0.245% |

All four arms passed the registered numerical fidelity test. Largest
suffix mean absolute NLL difference was 0.001291 nats; largest individual
difference was 0.006047. The corresponding full-frame oracle predicted
+0.175% pooled PPL; streamed-minus-oracle difference in the paired
effect was −0.000215 nats (limit ±0.003). Thus incremental execution
reproduced the oracle **including an unfavorable result** on these two
rows. Do not replace the separate 64-window development estimate or
claim Q4 superiority from these 96 targets.

All 192 width-one forwards accounted for 3,737,067,520 guest-file bytes
and 4,047,249,408 host-to-device bytes **each**. Both arms uploaded 4,096
auxiliary bytes at startup. Within row 0 prompt bills matched; within
row 32 the learned prompt union charged 131,072 extra bytes to both file
and H2D. CUDA reserved peak was 1,719,664,640 bytes in every arm (not total
board VRAM). WSL guest reads are not measured physical NVMe media reads.
No timing advantage was tested. Mac replayed all four raw score arrays and
packet receipts: all discrete fields and decisions matched and the largest
absolute numeric report difference was below 5e−15.

Recovery: `down-fallback-v1/dev-transfer-v1/stream-v1`; worker/auditor
source `0de8bde`. Run `scripts/audit_stream_transfer.py STREAM_DIR
DEV_TRANSFER_DIR ORIGINAL_MANIFEST DEV_NPY Q4_JSON FOUR_RESULT_SHAS`;
canonical pin order: row 0 ordinary, learned; row 32 ordinary, learned.
[Result and source archive hashes](evidence/mistral-fallback-stream-transfer.sha256).
