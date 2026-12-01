# Which part of a Marian residual file miss costs time?

Prospective diagnostic, not a speed trial. The preceding [six-projection
profile](MARIAN_PHASES.md) attributed ~0.70 seconds to fetch on each
959-call continuation traversal without separating kernel reads from
authentication. Do not infer that the SSD or hashing alone is responsible.

Repeat that panel and its four separate WSL2 GPU 0 scopes, unchanged
ordinary / instrumented / instrumented / ordinary, forward then reverse,
same warm-ups, host/slot limits, cold tags, fenced fc2 operations,
physical packets, complete model and reference receipts. Only in the
two instrumented workers time the one O_DIRECT preadv and the two calls
that authenticate and unframe the selected pair. Keep their true offsets,
lengths, stage and stripe indices. Check ordering and containment inside
the actual fc2 obtain-codes interval and match one pair to every file
miss (none to host/device hits). Keep SHA, CRC, parent and padding checks.
Report continuation-only totals and percentages of **outer fetch time**:
preadv, validated frame bodies, and remaining fetch work. The remainder
includes open/stat, arena allocation/copies, close, concatenation and
probe overhead. preadv is a guest syscall, not device-only NAND time.

Do not nominate a target unless the same component is uniquely largest
and ≥50% in both orders and the profiled/ordinary whole continuation
means are within 25% in each order. Also report the winner's fraction of
the full decoder time. This neither proves an optimization nor compares
against static. Opposite winners or a failed guard are valid results.

## Result: the guest read wins inside a miss, not across the decoder

Windows/WSL2 ext4, RTX 4090 GPU 0 (driver 610.88), torch 2.7.1+cu126,
batch one, two CPU threads, 4 GiB host and no swap. Two warm-ups outside
the estimates. All four separate traversals of the same 16 WMT24++
sentences reproduced every original teacher loss bit, prediction, band,
source tier and read-range digest. Each traversal had 959 continuation
steps with 2,429 physical file misses. The 96 additional misses on sentence
starts are excluded from the timing totals; including them, the scored
sentences requested 103,424,000 optional file bytes and uploaded 124,813,312
optional bytes per traversal. No new weights, corpus or unselected reads.

| Continuation fetch component | Forward: total ms / % of fetch / % of decoder | Reverse: total ms / % of fetch / % of decoder |
| --- | ---: | ---: |
| Actual 40 KiB `preadv` call | 403.64 / 55.95% / 6.08% | 398.98 / 55.80% / 5.96% |
| Two validated frame bodies | 154.62 / 21.43% / 2.33% | 153.73 / 21.50% / 2.30% |
| Remaining fetch work | 163.24 / 22.62% / 2.46% | 162.25 / 22.69% / 2.42% |

Ordinary → instrumented mean decoder time was 6.727 → 6.927 ms
(forward) and 6.724 → 6.982 ms (reverse), factors of 1.030 and 1.038.
Peak Torch allocations were 369,133,056 B in all workers; host cgroup
peaks ranged from 1,108,619,264 to 1,118,527,488 B. Allocation peaks
are not total GPU-client memory. Read time includes guest/kernel/host
effects: **not** a physical NAND measurement. The registered file-miss
target is the syscall, not validation. At fixed other times removing all
this syscall time would subtract only ~6% of the instrumented decoder
time, an arithmetic limit, not a measured gain or a forecast for a
changed pipeline. Do not drop integrity checks or claim the old
dynamic/folded latency gap is solved.

Registration `6636632`, worker `8147996`, final auditor `04bb847`.
For WSL use the same inputs as `scripts/run_marian_phases.py` with a **fresh**
output directory and `--split-fetch`. For CPU-only replay, extract the
[sealed original receipts](evidence/marian-fetch-split.sha256) into
`STUDY`; the parent `WMT` directory must already contain the sealed
`cache-v1/wide/teacher-stream` files. Run:

```sh
PYTHONPATH=src:scripts python scripts/audit_marian_phases.py WMT STUDY \
  25d5120b9cc095988658778a90fb7e44a9201e4be32fe0f13a3ce93ec03fd069 --split-fetch
```

The original reporter counted zero *timed* misses in ordinary workers
and mislabeled that as the real miss count. The final auditor counts
all four from qualified source-tier records, cross-checking instrumented
misses individually. These two counts (p0/p3: 0 → 2,429) are the only
changed fields. Both versions and the untouched workers are retained;
no timing run was repeated for this correction.

WSL and Mac independently reproduced the final report byte for byte.
Final WSL suite: 1,141 tests passed with no skips. Mac: 1,141 Python
cases, 29 explicit platform skips, and 13 of 33 native CTest cases run
without failure (20 platform skips).
