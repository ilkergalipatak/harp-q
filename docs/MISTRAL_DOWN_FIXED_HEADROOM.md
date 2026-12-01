# Fixed-packet Mistral down-projection headroom

Freeze before scoring. No new downloads. Only the qleaf train fit (32 ×
65 WikiText IDs); validate the source intervals against qswap, qgroup
and PROMPT_DEV seals without mounting the other panels. GPU 0, WSL2.
Use the original W6 gates, W8 attention, 59 up / 112 down bands per
layer/position and existing MC1 parents. Capture the complete natural
ordered up AND down ranks (not just membership hashes). Independent
fixed-tape replay must reproduce every rank and every one of the 2,048
NLLs before opening the interventions.

Primary: restore **all** 32 down projections to authenticated checkpoint
BF16 values, FP32 matmul, while preserving exactly the donor's physical
packet choices everywhere. Upstream hidden values still evolve normally.
Compare to original quantized control on suffix targets 17–64; first
16 separately. Paired two-sided 95% bootstrap intervals over 32 whole
windows, PCG64 620482, 10,000 draws. Negative throughout = recoverable
loss on this fit, positive throughout = harm, otherwise unresolved.
This is not a mathematical upper bound for NLL.

Decompose the same intervention with two additional cells: restore only
the **selected** 64-channel down bands or only their **omitted** complement
to BF16. These masks are fixed, not selected with oracle information.
The untouched entries keep their actual MC1 upper or parent weight.
Use symmetric two-factor NLL attribution, not additive percentages;
test dominance by the directly paired difference of the two contributions
(PCG64 620481 per existing attribution helper). No hybrid is a serving
candidate. A separate complete-MC1-upper arithmetic control measures
what the existing packed precision would buy if all down leaves were
available. Its implied extra leaf bodies are priced separately from
the fixed-tape primary. Do not infer physical I/O from the dense oracle.

Count the full logical quantized stage bill in each worker and the
additional diagnostic BF16 tensor bytes. Require authenticated inputs,
64 matched route records, 224 ordered projections, unique 4 GiB/no-swap
workers and independent explicit hybrid weight × input witnesses. No
external evaluation, reserve access, new model family or latency claim
from this test.

## WSL GPU 0 result

All six full-model forwards passed in separate 4 GiB/no-swap scopes on
the same boot. Replay reproduced every target loss and the complete
ordered packet tapes bit-for-bit. The verifier also inspected all 64
binary tapes, rejecting duplicate/out-of-bounds addresses. The Mac
recomputed all report fields from authenticated records; largest numeric
difference from WSL: 1.78e-15 (absolute PPL).

| Down intervention, all 32 layers | Suffix PPL | Relative to 11.36043 control (paired 95% interval) | Better windows |
|---|---:|---:|---:|
| All columns BF16 | 11.26432 | −0.846% [−1.201%, −0.524%] | 27/32 |
| Selected columns only BF16 | 11.35504 | −0.047% [−0.203%, +0.105%] | 12/32 |
| Omitted columns only BF16 | 11.26964 | −0.799% [−1.084%, −0.529%] | 25/32 |
| All columns at existing MC1 upper precision | 11.28130 | −0.697% [−0.961%, −0.437%] | 25/32 |

“Omitted” means the optional residual was not selected: the parent
weight was still used. Its restoration provided a larger suffix NLL
reduction than the selected side by 7.549 millinats/target [4.685,
10.301]. Interaction: +0.002 [−0.330, +0.269] millinats. None of the
first-16 contrasts resolved. This identifies where to look on these
training windows, not a deployable improvement. The MC1 all-upper arm
would require **224 MiB more optional bodies per position** without reuse;
the diagnostic actually performed dense arithmetic. The three BF16 arms
each consulted an additional 3.5 GiB of checkpoint tensors per forward.
Neither number is observed SSD traffic.

WSL recovery: `deployment32-v1/down-fixed-headroom-v1`; use the
[receipt hashes](evidence/mistral-down-fixed-headroom.sha256) with
`scripts/audit_down_fixed_headroom.py` (roster, then capture, replay,
exact, selected, omitted, full_upper; add `--files` on WSL). No reserve
access or evidence of superiority to an external system.
