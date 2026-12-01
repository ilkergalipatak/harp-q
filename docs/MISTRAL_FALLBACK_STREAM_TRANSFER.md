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
