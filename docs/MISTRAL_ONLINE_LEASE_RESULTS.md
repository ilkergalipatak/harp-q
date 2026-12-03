# Does unknown memory pressure change the Mistral result?

## Which kind of adaptivity?

The runtime does not know the next cache grant. It does know its own
packet sizes and the same two precision endpoints as its competitor.
At a zero lease it must drop the extra native cache and use the frozen
217-group low mask. Nonzero leases request the high hybrid endpoint;
only the extra storage changes (105 vs 210 MiB). Common weights have
the same first-use placement. This is genuine online admission and JIT
reading under an **imposed logical cache limit**; it is not prediction of
future tokens or actual external OS pressure on a 24 GB device.
See the [pre-result protocol](MISTRAL_ONLINE_LEASE_PROTOCOL.md).

## A byte ceiling, not a timing forecast

The actual two sealed indexes suffice to price every transition. At the
end of a call the desired cohort has filled on first use, so two consecutive
budgets determine every gate/up hit. At a change, retain the intersection,
then acquire only the missing desired entries on use. Include a full index
read per call, 597,491,712 common bytes steady and an extra 1,473,970,176
on prefill. This reproduces the prior physical nine-forward totals exactly.

| Previous → current grant (MiB) | HARP whole weight bytes | Seekable whole weight bytes |
|---|---:|---:|
| Any → 0 | 2,139,918,336 | 2,138,394,624 |
| 0 → 105 or 210 | 2,378,383,360 | 2,376,859,648 |
| 105 → 105 | 2,267,824,128 | 2,273,038,336 |
| 105 → 210 or 210 → 105 | 2,267,824,128 | 2,293,927,936 |
| 210 → 210 | 2,157,264,896 | 2,168,803,328 |

The table is steady-common; add the common cold surcharge only to call
zero. Initial extra cache is empty. Over **all 59,049 ten-call schedules**
HARP's saving is between **−0.06666% and +0.95285%**. Constant zero
attains the minimum; alternating 105/210 from cold attains the maximum.
For arbitrary call counts, summing positive denominators yields a
weighted average of individual savings (including 0% for the surcharge):
the upper bound is **1.13795%**, approached by alternation, and the lower
bound is **−0.07125%**, approached by staying at zero. Thus even selecting
the most favorable grant order cannot pass a **5%** whole-weight-read
screen for these two admitted cache policies. Not a theorem about all
quantizers, different native caches, other endpoints, or latency.

The physical panel starts at zero and traverses each directed transition
once. The random order is hidden from the worker, but the **multiset** of
transitions is balanced by design. Thus every such tour has the same
predicted total (23,751,147,520 vs 23,810,965,504 B); the randomization
changes the sequence of model states seen by the tokens and the ordering
of the clock observations, not that predicted sum. The 59,049 enumerated
orders are a separate calculation, not 59,049 random trials.

## Physical pair, GPU 0

WSL2/ext4, RTX 4090, driver 610.88, PyTorch 2.7.1+cu126. Deterministic
FP32, TF32 off, one 16-token prefill + nine observed-token decode calls,
row 1, persistent GPU KV. Two isolated processes with 4 GiB host/no swap
and 4 GiB GPU allocator caps. No uncounted warm-up; exclude identical
182,312,960 B startup from each request. The controller revealed
**0, 210, 105, 0, 105, 105, 210, 210, 0, 0** MiB after successive READY
messages. Randomized arm order: HARP, then two-endpoint seekable.

| Observed | HARP | Seekable, whole-group retention |
|---|---:|---:|
| All model-file bytes | 23,751,147,520 | 23,810,965,504 |
| Guest process read bytes (broader counter) | 24,094,334,976 | 23,814,193,152 |
| Gate/up read operations including indexes | 9,726 | 5,656 |
| Peak host cgroup bytes | 2,564,677,632 | 1,809,829,888 |
| Peak PyTorch reserved GPU bytes | 2,298,478,592 | 2,252,341,248 |
| Prefill (seconds) | 58.89 | 58.83 |
| Median of nine decode calls (seconds) | 61.84 | 67.03 |
| Sum of nine decode calls (seconds) | 541.67 | 575.93 |

The independent replay matched **every extent, cache fill, eviction and
hit**, and all ten full-score / observed-loss / active-KV comparisons.
Both sides paid cache fills. At 210→105 MiB HARP kept 112 terminals and
evicted 112, physically releasing 110,100,480 native bytes. The whole-group
reader kept 19 groups, evicted 28 and needed six new ones at 105 MiB.
These were exact per-capacity optima, not necessarily optimal given a
distribution over transitions. The all-file saving was **59,817,984 B
(0.2512%)**, yet HARP's broader guest counter was **1.176% higher**;
neither is a host SSD device counter.

On this one pair HARP finished six of nine decode calls sooner. The
paired median time ratio was 0.92254 and the sum was **5.949% lower**.
All three zero-grant decode calls were slightly *slower* for HARP. An
untimed equality witness was kept outside the timed forward; admission,
eviction, integrity checks, physical reads and GPU completion are in
the clock. This is one order and one short input, no independent timing
replication or causal attribution to the 0.2512% byte difference.

## Stronger control: remove the whole-group cache restriction

This [post-primary physical check](MISTRAL_TWO_ENDPOINT_UNION_PROTOCOL.md)
does not need the 217-group mask at packaging time. Store all 448 low
extents and 448 upgrades. In even layers a mandatory parent and middle
are concatenated, unchanged; their independently authenticated terminal is
the upgrade. In odd layers store the parent and separate middle. Permit
the same native terminal retention as HARP. No recompression, duplicating
high endpoints, or link back to another pack's payload.

| Paid gate/up bytes on actual direct reads | HARP | Mask-independent two-endpoint bank | New read calls vs HARP |
|---|---:|---:|---:|
| All 448 low | 1,312,964,608 | 1,312,952,320 | 449 vs 673 |
| All 448 high, no prior cache | 1,780,891,648 | 1,780,879,360 | 897 vs 1,121 |
| All high, 224 warm terminal hits | 1,559,773,184 | 1,559,760,896 | 673 vs 897 |
| New mixed mask: 230 high, 84 terminal hits | 1,469,931,520 | 1,469,919,232 | 595 vs 819 |

Both real banks were opened with O_DIRECT and the original ordered
frames, parent dependencies and effective source hashes matched for
every group. The warm test retained actual native payloads separately
for each reader (220,200,960 B); mixed evicted one third of even IDs and
retained 146,472,960 B. These were host correctness replays, not a third
full-model GPU clock. Allocated disk blocks were 1,780,899,840 B (HARP)
vs 1,780,887,552 B (new); logical lengths were 1,780,891,648 vs
1,780,879,360 B. No free extra storage.

**Constructive result:** every even group always needs both original
lower frames in these two operating points. Concatenation preserves their
bytes and saves one read for each of 224 groups. Both readers then fetch
exactly the same optional frames at identical native residency. The new
index is 61,440 rather than 73,728 B. Thus for **any low/high mask** in
this endpoint family the simpler layout requires **12,288 fewer bytes
and 224 fewer read operations per full gate/up pass**, not a special
case fitted to the 217-group mask. This explains why the previous small
byte advantage cannot be claimed as intrinsic to fine-grained residual
packaging. It says nothing about a third useful even-layer endpoint,
separately cached mandatory parents, four arbitrary precisions, or the
wall-clock performance of the new reader.

## What costs time inside group delivery?

The [separate stage profile](MISTRAL_GATE_DELIVERY_PROFILE_PROTOCOL.md)
used unmodified high weights, two groups from each of 32 layers, first
forward then reverse order (128 checks). Each complete FP32 output hash
matched the original GPU reader. Wall-time shares below are **ranges
across the four order/parity strata**, not confidence intervals or a
breakdown of the full model.

| Operation | Share of measured gate/up group delivery |
|---|---:|
| Existing CPU rANS wrapper (includes its memory copies) | **60.13–62.13%** |
| Other host decoding / unpacking | 19.29–20.06% |
| GPU expansion incl. explicit synchronization | 11.47–12.49% |
| Packed upload incl. explicit synchronization | 2.32–2.95% |
| Frame authentication | 1.94–2.44% |
| Direct read plus copying its result | **1.10–1.46%** |
| Reconstructed-byte authentication | 0.98–1.20% |

Host cgroup peak 938,606,592 B; PyTorch reservation 180,355,072 B
for this component-only test. The >50% criterion passed **only for
the rANS wrapper**, in all four strata. This is not evidence that NVMe
is irrelevant to models with another codec or on another machine.
It also does not explain the difference between the two full readers
causally: this breakdown is of the split reader only.

## One C++ change, no new weights or wire format

The [native lookup experiment](MISTRAL_RANS_LOOKUP_PROTOCOL.md) replaced
only the four-symbol range search in the rANS decoder with a per-stream
4 × 4,096-entry lookup (64 KiB). Table setup, context validation,
renormalization and terminal-state checks remain charged. It uses the
same encoded bytes, existing encoder and old C++ decoder as comparator.
Two symbols in the same GCC 15.2.0, C++17, `-O3` host shared object;
the machine has no `g++-12` and no toolchain was installed. This is host
code, not a CUDA compiler change. Native tests on both hosts checked
known inputs, malformed streams and parity with the original.

| Complete group delivery: new / old time | Even layers | Odd layers |
|---|---:|---:|
| Forward traversal, paired alternating arm order | 0.7760 | 0.7710 |
| Reverse traversal, arm order reversed within group | 0.7841 | 0.7779 |

The wrapper itself took **35.2–35.5% less time**. Complete group delivery
took **21.6–22.9% less** in all four strata, passing the >10% admission
threshold. Time outside the wrapper was within 0.9% across variants.
All **256** complete GPU FP32 group outputs matched the original
profile's pinned identities. Same measured payloads, no security check
removed, no extra cores, 4 GiB host scope/no swap and 180,355,072 B
PyTorch reserved peak. [Native component evidence](evidence/mistral-rans-lookup.sha256).
This is a decoder improvement available to **both** readers, not proof
of a HARP-specific token-speed advantage.

To build the host research library from a configured Release tree use
`cmake --build <build-dir> --target harpq_anchor_entropy`. It exports
the original encoder/decoder and the opt-in `hq_anchor_dec_lut`;
the differential native test links this same shared target. This does
not change the default precision, public model format or CUDA kernel.

## Why this is not an external quality result

The independent [fixed high endpoint](MISTRAL_LANE_TAIL_RESIDENCY.md)
previously passed the +1% native Q4_K_M perplexity margin on 256 disjoint
histories × 47 targets (upper +0.577%). That experiment used a fixed
even-layer terminal policy and a **different scoring window**. The
[217-group temporal schedule](MISTRAL_MIDDLE_RESULTS.md) instead had
a +1.780% upper bound on the short 64-history development task. Neither
panel provides a new quality result for this online cache order. We did
not re-open either reserve or fit a policy on these scores. Likewise
the [earlier native-Q4 timing](MISTRAL_FRESH_VERIFIER.md) used another
transport and memory setup; do not divide its clock by the one here.

## Reproduction

The [online clock](evidence/mistral-online-lease.sha256), [mask-free
reader](evidence/mistral-two-endpoint-union.sha256) and [group profile](evidence/mistral-gate-delivery-profile.sha256)
ledgers are relative to the earlier `physical.bkW0Fq` directory; the new
leaf is `online-lease.5elRAF`. Call the tools with the earlier physical
study environment, from the **bank** directory, not the result leaf:

```sh
export OUT="$PWD/online-lease.5elRAF"
export PYTHONPATH="$OUT:$PWD:$PWD/..:$PWD/../..:$PYTHONPATH"
(cd "$OUT" && sha256sum -c --quiet source.sha256 && sha256sum -c --quiet union-source.sha256)
"$py" "$OUT/price_online_lease.py" | cmp - "$OUT/quote.json"
"$py" "$OUT/audit_online_lease.py" | cmp - "$OUT/report.json"
"$py" "$OUT/check_two_endpoint_union.py" | cmp - "$OUT/union-report.json"
```

The commitment and subsequently revealed draw allow replay of the grant
order; wall-clock samples will not be identical on replay. Launch fresh
workers only in a new study directory; builders refuse to overwrite the
banks. No weights, raw activations, model scores or benchmark arrays in Git.
