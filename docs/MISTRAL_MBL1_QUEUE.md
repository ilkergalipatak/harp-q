# MBL1: exact range batching on WSL ext4

Storage-only qualification; frozen before a real queue result. Do not
change the allocation, format, old serial implementation's semantics,
model, masks or any scores. Take exactly the two weight sidecars and 96
selected requests in the [physical study](MISTRAL_MC1_DOWN_BANDS.md)
plus the four known absent-leaf controls. No GPU, no clocks on a shared
drive, no future tokens, no new weights. Required inputs: authenticated
sidecars and old receipt/selector metadata only.

Read and authenticate the 12-KiB header/catalog first, in every selected
request. Then compare serial O_DIRECT preadv, io_uring depth 1, and
io_uring depth 64 on exactly the same coalesced intervals. Never read
through a gap. Require binding to STATX_DIOALIGN, a regular O_DIRECT
descriptor, exact native submission offsets and lengths, a unique successful
CQE with exact byte count for every SQE, and identical CRC32C/SHA-256
verified compact GPU-wire bytes. Missing optional files must issue no
data reads. Report data SQEs, CQEs, positive submit calls, wait-only
calls and byte charge separately from the serial metadata calls. For
advancement, at depth 64 require at least a 10× aggregate reduction
in positive submit calls relative to depth 1 in addition to all
correctness gates. The count of device reads need **not** go down.
No latency or full-model speed inference.

The narrow read-only Linux adapter uses the existing kernel UAPI; the
single-owner ring has no polling thread or registered files/buffers.
Data offsets and identities come from the admitted MBL1 selection.
[Setup](https://man7.org/linux/man-pages/man2/io_uring_setup.2.html)
and [submission/completion](https://man7.org/linux/man-pages/man2/io_uring_enter.2.html)
are distinct operations. Multiple successful operations in one submission
are not multiple concurrent NAND requests by definition.

### Result: identical selected data, fewer submission calls

On Windows/WSL2 (Linux 6.6.87.2-microsoft-standard-WSL2, project ext4),
the synthetic direct-I/O suite passed at depths 1, 2 and 64. A second,
network-isolated CPU-only worker saw the two real Mistral files and
pinned metadata, **not** the original pack frames. Its cgroup had
1 GiB RAM, no swap, peak 91,836,416 bytes. No clocks or GPU work were
part of this test. The separate long GPU quality panel was running.

| 96 selected requests | Serial preadv | Queue depth 1 | Queue depth 64 |
|---|---:|---:|---:|
| Header/catalog reads | 96 | 96 | 96 |
| Successful body ranges | 5,450 | 5,450 | 5,450 |
| Body submit calls / wait-only calls | 5,450 synchronous reads | 5,450 / 5,450 | 110 / 110 |
| Total file bytes incl. metadata | 705,822,720 | 705,822,720 | 705,822,720 |

There were zero gap bytes and no body read on any of four missing-file
controls. Every selected, integrity-checked body and the resulting
GPU-wire image matched the original serial path byte for byte. Depth
64 used 50 submissions for 2,750 dynamic ranges and 60 for 2,700
fixed-mask ranges. The **49.55×** reduction vs depth 1 passes the
preregistered 10× *submission-call* threshold. Neither file bytes nor
the number of submitted read operations decreased. This does not measure
device IOPS, achieved bandwidth, H2D, language quality or token latency.

Across all **32** layers, a separate **model**, not a physical run:
group each archived dynamic mask's maximal contiguous runs in chunks
of 64, without crossing a matrix boundary. For the 12 saved inputs per
source this needs 32 batches/position on WikiText (0/384 masks exceeded
64 runs) and 32–35 on Shakespeare (11/384 exceeded 64). This assumes
the kernel accepts each group in a single submission and excludes metadata
and wait calls. This model predicts neither actual submissions nor latency.

Reproduce with `bash scripts/run_mc1_band_queue_wsl.sh SCREEN_ROOT
WSL_ROOT MC1_PACK CRC PYTHON`, with the source archives and library
from the [receipt list](evidence/mistral-mc1-down-bands.sha256) staged
in `down-band-screen-v1/band-queue-v1`. Pass the worker archive hash as
`HARPQ_MBL1_QUEUE_WORKER`; use a fresh output directory. The portable
command `scripts/check_mc1_band_queue.py audit QUEUE_RAW SHA SCREEN_RAW`
reconstructs requested addresses from the frozen masks, checks every
SQE/CQE pair and regenerates the WSL report. It produced the same report
SHA-256 on Mac. No weights were transferred. Do not admit token-clock
or deployment claims on this storage qualification alone.
