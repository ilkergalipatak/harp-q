# HARP-Q container and stage codec v1

Status: executable reference specification. Integer fields are little-endian. Any incompatible
change increments the relevant version and is recorded in `DECISIONS.md`.

The opt-in [v2 chunk format](FORMAT_V2.md) has a separate Python writer/reader and CPU oracle.
It does not change this v1 contract or the default CLI; native v2 support is still pending.

## Directory layout

```text
model.harpq/
├── manifest.json
├── index.bin
├── boot.pack
├── base.pack
├── refine-1.pack
├── refine-2.pack
└── refine-3.pack
```

`boot.pack` always exists, including when empty. Stage zero packets live in `base.pack`; stage
`n > 0` packets live in `refine-n.pack`. A stage-zero packet is required and executable. Higher
stages are optional and form an ordered dependency chain. The canonical v1 writer leaves an empty
`boot.pack` at zero bytes and zero-pads every non-empty pack tail to the manifest alignment.

## Manifest

`manifest.json` is UTF-8 JSON serialized with stable key ordering. It declares:

- format name `harpq-container` and `format_version = 1`;
- packet alignment, currently 4096 bytes;
- `index.bin` size and SHA-256;
- packet count;
- exact size and SHA-256 of every pack;
- user/model metadata containing only finite JSON values.

The declared pack size is its physical file size, including inter-packet and trailing padding.
SHA-256 protects immutable whole-file identity and distribution and therefore covers those padding
bytes as well as payloads. It is not a substitute for the per-packet checksum used after an
asynchronous read.

## Binary index

The index starts with `<8sHHI`:

| Field | Value |
|---|---|
| magic | ASCII `HARPQIDX` |
| version | `1` |
| flags | `0` |
| record count | unsigned 32-bit |

Each record is a 32-bit byte length followed by canonical UTF-8 JSON. A record identifies the
packet, logical stage, canonical pack, aligned offset, payload length, CRC32C, dependencies,
optionality, and codec metadata. Length-prefixing makes unknown/truncated records unambiguous while
keeping the reference reader language-neutral.

Every payload offset is a multiple of 4096. The canonical writer fills both inter-packet and final
pack padding with zeroes. Padding bytes are not part of a packet checksum or packet length: the
record length and CRC32C cover only the logical payload. A production packer may later coalesce
adjacent tile payloads to reduce read amplification; such coalescing must remain explicit in the
index.

For one packet, let `physical_length = ceil(length / alignment) * alignment`. Its extent is safe to
submit as one complete aligned direct read only when
`offset + physical_length <= declared_pack_size`. Canonical v1 output satisfies this predicate for
every packet because non-empty pack tails are padded. A legacy v1 pack whose terminal payload ends
at an unaligned EOF remains valid and readable through the buffered reader; failing the predicate
means that terminal extent is not evidence of `O_DIRECT` readiness and requires an explicit
buffered fallback or rejection by a direct-I/O backend. Readers must not reject such legacy packs
solely because their total size is unaligned.

That pack-level predicate is necessary but not sufficient for the Linux direct backend. A runtime
may submit the extent through `O_DIRECT` only when `statx` returns non-zero `STATX_DIOALIGN` memory
and offset alignment and the file offset, physical length, and destination satisfy those values.
The first backend issues ordinary `IORING_OP_READ` operations into aligned `PacketRing` slots; it
does not use io_uring fixed-buffer registration. If authoritative alignment is unavailable, direct
I/O is explicitly unsupported. If only the aligned terminal extent crosses a valid legacy EOF, the
result is explicitly `buffered-only`; selecting the compatible buffered reader is a caller policy,
not a silent backend fallback. CRC32C continues to cover only the logical packet bytes.

The reference scheduler keeps logical resident bytes separate from physical I/O bytes. Until a
coalescing plan exists, one direct packet read is rounded up to the manifest alignment. Traces
record both counters and their ratio; cache capacity is charged only for logical resident bytes.

## Progressive matrix stage payload

The packet metadata identifies:

- codec `harpq-progressive-stage`, codec version `1`;
- matrix ID and zero-based stage index;
- original, padded, and tile shapes;
- group size and FP16 scale shape;
- packed-code byte count and total available stages;
- caller metadata, including the prefix distortion curve when calibrated.

The payload header is `<8sHHII`:

| Field | Value |
|---|---|
| magic | `HQSTAGE\0` |
| codec version | `1` |
| stage index | unsigned 16-bit |
| packed code bytes | unsigned 32-bit |
| FP16 scale count | unsigned 32-bit |

The header is followed by packed signed-int2 codes and little-endian FP16 scales. Codes use the
two's-complement alphabet `[-2, -1, 0, 1]`; four consecutive values occupy one byte, starting at
the least-significant two bits.

## Dependency and fallback rules

- Stage zero has no dependency and is never optional.
- Stage `n` depends on stage `n-1` of the same matrix.
- A valid request is a contiguous prefix; an isolated residual is invalid.
- Missing `base.pack` is fatal.
- A missing pack is tolerated only when all of its indexed packets are optional.
- Requesting an unavailable optional stage resolves to the nearest available dependency.
- A missing residual also makes its dependent descendants unavailable.

The reader validates metadata, index SHA-256, dependency closure, extent non-overlap, pack
SHA-256, then packet CRC32C. `--skip-sha256` may shorten local inspection but payload CRC32C remains
available through explicit verification.

## Native v1 reader policy

`ContainerReader` (`HARPQ::container`) reads the existing v1 Python output on POSIX. It retains
verbatim manifest and record JSON and checks the progressive matrix descriptors before use.
Default ceilings are 16 MiB manifest, 64 MiB index, 256 MiB logical packet, 100,000 records and
1,024 packs. A record is at most 16 MiB, JSON nesting at most 64; integer tokens must fit int64 or
uint64, and extents must fit nonnegative int64. Duplicate keys, nonfinite values and unsupported
matrix codecs are rejected. These implementation limits do not introduce a new wire version.

SHA-256 is mandatory here (no skip flag). All present packs are scanned using a 64 KiB buffer at
open; an existing corrupt optional pack is not treated as merely absent. Children must be regular
files, not symlinks or FIFOs. Files must remain immutable while the reader is alive. Retained
descriptors and identity/timestamp checks prevent pathname substitution and detect ordinary
in-place modification, but do not authenticate the publisher or provide a concurrent-writer snapshot.

`RunContainerGemv` (`HARPQ::container_gemv`, Linux/CUDA) consumes those descriptors and caller-owned
host input/bias vectors. It uses the existing serial stage-addition kernel path with prefix 1–4;
no test sample metadata is needed. Missing residuals or invalid optional payloads return the last
committed prefix with an explicit stop reason; base/metadata/CUDA errors remain fatal. Canonical
aligned files take `io_uring + O_DIRECT`; legacy unpadded tails are explicitly refused by this API,
while `ReadStage` remains buffered-compatible. Physical-byte and applied-logical-byte counters
exclude opening-time SHA scans. The default 64 MiB packet budget caps each host/GPU packet slot,
not all memory. Whole-stage packets exceeding that cap require a future chunking design; the
reader must not silently split them or alter the v1 interpretation. See D-031.

## Quantization contract

Weights use `(out_features, in_features)` layout and are padded to `128 x 128` tiles by default.
Each of four stages approximates the previous FP32 residual using signed int2 codes and FP16
group scales. The encoder forms the next residual from the exact FP16-decoded stage, so decoder and
encoder prefixes agree. Prefixes 1–4 correspond to nominal 2/4/6/8 code bits per padded weight.

The CPU reference operation accumulates `X @ residual_stage.T` independently. Serialized bytes and
materialized FP32 prefix weights must match exactly. For the current FP32 CUDA cuBLAS oracle, every
finite output element must satisfy
`abs(actual - expected) <= 1e-4 + 1e-4 * abs(expected)` for every prefix. A fused kernel may change
arithmetic ordering or output dtype only after a separate tolerance is recorded before tuning. The
first FP32 fused GEMV uses
`abs(actual - expected) <= 2e-4 + 2e-4 * abs(expected)` because it performs a block reduction and
FMA accumulation directly from int2/FP16 stage views; see D-018 and D-019 in `DECISIONS.md`.

## Scheduler trace v2

Scheduler traces are separate JSON artifacts with `format = "harpq-scheduler-trace"`. Version 2
extends, but does not change, the container format described above. Its serialized config includes
`feedback_window_size`, `feedback_min_samples`, and `feedback_quantile`; the defaults select p95
after at least three samples in a 32-sample rolling window. Each request also carries a non-empty
`service_class`.

An event may contain an ordered `observations` array. Each `ServiceObservation` contains:

- a globally strictly increasing non-negative `sequence_id` and diagnostic `packet_id`;
- positive `logical_bytes` and `physical_io_bytes >= logical_bytes`;
- a non-empty `service_class`;
- positive `critical_path_us`;
- optional non-negative `io_service_us` and `h2d_service_us`, neither greater than the critical
  path.

The feedback key is exactly
`(service_class, logical_bytes, physical_io_bytes)`; no neighboring-size interpolation or
cross-class pooling is implicit. Once a bucket reaches its configured minimum, the estimate is the
nearest-rank configured quantile of its bounded insertion-order window. Otherwise the serialized
fixed-latency/bandwidth model applies. A request's explicit `transfer_us` overrides both paths.
Observation ingestion and the scheduling decision are one atomic state transition; failure rolls
back feedback and sequence state along with the cache.

The decision records a `transfer_estimates` entry for every request with the estimate value, source
(`request`, `feedback`, or `config`), and feedback sample count. This is a hypothetical reload cost
used for scoring even when the packet is resident; `loaded`, `copy_time_us`, and byte counters remain
the authority for actual transfer work. `critical_path_us` is the only observation used by policy.
I/O and H2D component fields are audit metadata and must not be summed to manufacture an overlap
estimate.

Readers continue to accept version 1 traces and replay them with their original explicit or
modeled transfer costs. A v1 trace omits feedback config, request service classes, observations,
and transfer estimates; those fields cannot be silently interpreted as v1 semantics even when an
array is empty or a value equals the v2 default. Conversely, every v2 feedback field is required.
Known trace versions use an exact field set at the root and at each config/cache/event/request/
decision/observation/estimate object, so unknown or missing fields fail before replay.
