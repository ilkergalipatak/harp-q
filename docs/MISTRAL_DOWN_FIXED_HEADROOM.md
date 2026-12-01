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
