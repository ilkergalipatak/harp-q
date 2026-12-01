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
