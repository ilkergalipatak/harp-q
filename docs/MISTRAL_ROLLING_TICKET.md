# One same-layer terminal ticket on full Mistral

Registered before the first GPU run. Parent: [physical terminal-chain
profile](MISTRAL_TERMINAL_CHAIN.md). Fixed hypothesis: prepare verified
base and middle of group B while reading and verifying the already
admitted terminal of A. Never anticipate a terminal before its own
parents or cross a layer, request, budget transition or unselected
group. One original terminal scratch; keep at most two sets of packed
device parents. Emit A then B; unchanged first-use fill / GPU hits.
No new weights, quality panel, or changes to default execution.

Use real O_DIRECT, original CRC32C/SHA-256, index/ancestor identity,
GPU transfer-complete fence before source release, exact whole scores
and active KV, guest fd/offset/length multiset and measured H2D per
forward. Check every group's actual H2D / expand order and charge
extra memory in fresh scopes on WSL 4090 GPU 0. Require real fault
fixtures (short/corrupt/stale/substituted/wrong release) and physical
S/E witnesses before timing. B=previous E down-loan control; S=same
two-group ordering and ticket worker started at join; E=worker at
admission. Eligibility and precision identical. Same 16 prefill + eight
teacher-forced decodes, warm row 4, development rows 40–47. Host
high/max 1472/1536 MiB, no swap; sampled board/allocator cap 2560 MiB.
Keep distinct S/E profile vs uninstrumented receipts. If eligible,
time B/S/E, E/S/B, S/E/B, B/E/S across four blocks. Require >5%
median nine-forward reduction, at least 6/8 wins and non-worse
decode p95 against both controls. Only an internally passing result
earns a fresh independent native Q4 replication; do not open another
model family or held-out data on the strength of a profile.

Post-admission amendment, before any timed comparisons: the initial
serial witness and a separately allocated single-mmap lease witness
failed the measured prefill's exact guest-I/O gate. Keep both failures.
Two diagnostic serial runs (default and two glibc arenas) passed that
gate but both incurred substantial memory.high events. Neither is an
admission witness or a timing sample. Try one fresh B/S/E design with
glibc mmap and trim thresholds both fixed at 131072 bytes in every
worker; the hypothesis is less retained transient heap, not cheaper
authentication. Do not subtract unattributed guest bytes, rerun a
failed timing cell to select a pass, or pool clocks across settings.
In the completed default diagnostic, all 2,688 device groups were
identifiable, but 224 terminal transfer end stamps landed after their
CPU release stamp (maximum 8,088 ns). A CUDA event alone is not
sufficient cross-clock evidence. Before opening the amended witnesses,
add a diagnostic-only readback of the first/last 32 actual destination
bytes, matched against the leased source before release; require both
physical D2H events after the terminal H2D and before its expand. No
clock offset is fitted and no witness timing enters the speed panel.

## What was actually verified on GPU 0

Full 32-layer Mistral-7B-v0.1; original hybrid quantized endpoint,
FP32 activations/KV and TF32 off. WSL2 6.6.87.2, ext4, Threadripper
PRO 9955WX, RTX 4090 driver 610.88, PyTorch 2.7.1+cu126. Same
token matrix, batch one, 16-token prefill plus eight teacher-forced
decode forwards. Cache fill at step 3, release at step 7. Active KV
stayed on device. See the [parent study](MISTRAL_DOWN_LOAN.md) for
precise packing, warm-up and cache accounting. No download.

The materialized run and the single-scratch run both stopped after
the first measured prefill. All ten completed score vectors in each
matched the incumbent prefix. In a separate diagnostic of the first
implementation, the only differing measured validation field was
guest read bytes (+368,640); the leased run had +495,616. Neither
was admitted. Two diagnostic replicas of the leased serial path gave
the original **3,965,190,144 B** exactly, with identical scores and
KV throughout. Per-thread prefill direct bytes were 2,071,461,888
(main), 1,673,527,296 (coupled I/O), and 220,200,960 (terminal).
No observed major fault in those particular prefill intervals. Host
high events over the full scope: 1,730 vs 1,688. Limiting glibc
arenas alone did not isolate the cause of the earlier excess. These
are process/guest counters, not bare-metal NAND traffic.

Both amended *independent* physical witnesses passed. Every measured
forward had the same full token scores and GPU KV digest as the
incumbent, the same extents with multiplicities, and the same H2D
total (52,876,541,952 B over 18 forwards per arm). Each arm checked
2,688 actual terminal H2Ds and the following expand, including
172,032 B of diagnostic edge readback. Both stayed at or below
2,552 MiB sampled board and 2,153,775,104 B reserved by PyTorch.
Host high events remained nonzero (762 serial; 667 early), with zero
hard-limit events, zero OOM and no swap. This does not establish
the allocator as a causal fix. Real-files fault audit: two healthy
publications and fourteen correct rejections, no writes to packs.

| Physical witness (not a clock) | Serial ticket | Early ticket |
|---|---:|---:|
| Starts before demand / 2,688 | 0 | 2,496 |
| Fully verified by demand / 2,688 | 0 | 2,450 |
| Overlap with the next parent's checks / 2,496 eligible | 0 | 2,496 |
| Mean joined wait on terminal-reading decodes (ms) | 197.08 | 31.33 |
| Mean terminal read + proof service on those decodes (ms) | 178.27 | 260.48 |

Starting early hid wait, but individual reads/proofs also took longer
under concurrency. The witness median decode was +21.75% (serial) /
+6.88% (early) relative to a *prior*, unprofiled incumbent clock;
this combines observer and candidate effects and cannot price either.
Use only the separate fresh, identically configured, uninstrumented B/S/E panel
for latency conclusions.

## Replay

Start from the [previous sealed environment](MISTRAL_TERMINAL_CHAIN.md#replay).
Set `TP` to its accepted profile directory, set `WV` to a new private
directory, prepend both to `PYTHONPATH`, and stage the six files
named by `launch_rolling_ticket.sh`'s execution manifest there.
Keep all original read-only pack/index paths. From `WV`, in order:

```sh
(set -C; "$py" fault_rolling_ticket.py > faults.json)
bash launch_rolling_ticket.sh witness
(set -C; "$py" audit_rolling_ticket.py witness > witness.json)
bash launch_rolling_ticket.sh clock
```

Never reuse a cell. A failed assertion stops progression. For read-only
replay compare stdout from each audit to its original file with
`cmp`; do not re-run inference into existing directories.

After a completed panel, stage `analyze_rolling_phases.py` and
`wave_phases.py` and write `phases.json` once from the former's
stdout. The phase split is descriptive; positions are not independent
requests. Only if *both* registered internal comparisons pass, run
`"$py" -u external_group_lookahead.py wave-launch`. It interleaves
eight fresh native Q4 histories with four fresh HARP processes,
checks each native cold-file state and pins the same process
allocator settings on both sides. Conditional code is not evidence
that the external experiment was run.
