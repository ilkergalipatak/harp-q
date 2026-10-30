# HARP-Q chunk container v2

Status: Python encoder, POSIX reader and transactional CPU oracle implemented (C1–C3).
Native/CUDA support is not implemented yet. See `SPEC_CHUNKED_CONTAINER.md` and decision D-032
for the approved native execution contract. This format is opt-in: the default CLI and v1 APIs
still produce/read v1. V1 and v2 readers reject the other version; no implicit conversion occurs.

## Layout and payload

Files retain the v1 names: `manifest.json`, `index.bin`, `boot.pack`, `base.pack`, and
`refine-1.pack` through `refine-3.pack` as needed. This first v2 implementation requires an empty
`boot.pack`; it does not serialize boot payloads. Nonempty pack sizes and packet offsets are
4096-byte aligned. The writer zero-pads each packet, including the last packet in each pack.

A matrix has 128×128 tiles, minimal edge padding, group size dividing 128, and 1–4 ordered
2-bit residual stages. Each chunk covers one tile row and consecutive tile columns. Its ordinal
is tile-row-major. The last chunk of each row can be shorter. The geometry is shared by all stages.

For `t` tile columns and group size `g`:

```text
scale_shape    = [1, t, 128, 128/g]
code_bytes     = 4096*t
logical_bytes  = 20 + 4096*t + 2*t*128*(128/g)
physical_bytes = ceil(logical_bytes/4096)*4096
```

The writer chooses the largest `t` fitting its physical packet cap (default 256 KiB, a multiple
of 4096), capped by the matrix width. It rejects a cap smaller than one tile. This is a packet
limit, not a total RAM/VRAM limit. It copies packed codes and FP16 scale bits without requantizing.
Code bytes are **local row-major**, not concatenated tile blobs; scale order remains tile-based.
Nonzero padding bits in existing matrices are preserved, even though execution crops edge rows
and columns to the original shape.

Each payload uses the unchanged 20-byte v1 `<8sHHII` header: magic `HQSTAGE\0`, codec version 1,
global stage index, local code byte count, and local FP16 scale count. Packed signed-int2 codes
are followed by little-endian FP16 scales. Only the v2 descriptor interprets this local geometry.

## Manifest and index

The manifest has exactly these fields:

- `format`: `harpq-container`; `format_version`: integer 2; `alignment`: integer 4096.
- `index`: `{name: "index.bin", size, sha256}`.
- `packet_count`: total number of indexed chunk-stage records.
- `packs`: entries `{name, size, sha256}`; exact set of referenced stage packs plus `boot.pack`.
- `matrices`: entries `{id, original_shape, padded_shape, tile_shape, group_size,
  total_stage_count, chunk_tile_columns, user}`. Shapes are two-element integer arrays.
- `metadata`: a finite-JSON object.

Matrix IDs are unique nonempty Unicode strings without NUL, treated as opaque IDs, never paths.
`user` is a finite-JSON object. Integers used as geometry/counts cannot be booleans or floats.

The binary index starts with `<8sHHI`: `HARPQIDX`, version 2, flags 0, record count. Each record
is a little-endian unsigned 32-bit byte length followed by a UTF-8 JSON object. Its fields are
exactly `id`, `stage`, `pack`, `offset`, `length`, `crc32c`, `dependencies`, `optional`, `metadata`.
`dependencies` must be an array of IDs; `optional` must be a boolean. `length`/CRC32C cover only
the logical payload. Pack size/SHA-256 cover padding too.

Packet identity is `matrix_id + ":chunk:" + chunk_index + ":stage:" + stage_index` using decimal
ordinals. Stage zero is required; each later stage is optional and depends exactly on the
preceding stage of the same chunk. Pack names are canonical for the stage. All base chunks must
be indexed; optional chunks may have shorter indexed prefixes, but no orphan residuals.

Record metadata has exactly:

```text
codec = "harpq-progressive-chunk", codec_version = 1,
matrix_id, stage_index, chunk_index, tile_row, tile_column, tile_count,
scale_dtype = "float16-le", scale_shape, code_bytes, user
```

Redundant geometry is checked against the catalog. Extents must not overlap and their rounded
physical end must fit the declared pack size, even when an optional pack is absent. The writer
orders packs by stage, then records by matrix ID and **numeric** chunk ordinal. Readers do not
infer computation order from input record order. Writer JSON uses sorted keys, no extra whitespace,
UTF-8 and finite values; readers also accept otherwise-valid JSON whitespace/key order.

## Reader validation and limits

The POSIX reader retains regular-file descriptors opened relative to its directory descriptor,
rejects symlinks for that directory and its immediate children, and uses nonblocking opens to
reject FIFOs without waiting. Ancestor directories must be trusted. Files must remain immutable
and the reader is confined to one owner thread; it is not a concurrent storage service.

Opening checks index and every present pack SHA-256 with a 64 KiB hash buffer, including optional
packs and padding. Hashing scans all present pack bytes; it is not on-demand startup. A missing
optional pack is allowed; a present hash-invalid pack is fatal. Device/inode/size/mtime/ctime
signatures are checked after validation and before/after packet reads. Retained descriptors avoid
path-replacement races, but do not replace the immutability precondition or authenticate files
from an untrusted author. Every successful `read_chunk` checks logical length and CRC32C again.

Resource limits are 16 MiB for manifest/each JSON record, 64 MiB for the whole index, 100,000
records and 100,000 catalog entries, JSON nesting depth 64, and JSON integers in
`[-2^63, 2^64-1]`. Geometry/extents use checked nonnegative signed-64-bit bounds; payload counts
must fit their unsigned-32-bit header fields. Duplicate JSON keys, unpaired Unicode surrogates,
nonfinite numbers, extra schema fields, and trailing index data are rejected. The JSON depth
check follows parsing; Python recursion errors are converted to format errors.

The reader's `max_packet_bytes` defaults to **256 MiB** as an input-resource ceiling, not the
writer's 256 KiB layout choice. Pass a smaller ceiling to reject packs exceeding a runtime budget;
the reader never silently repartitions. Metadata is bounded but resident, with Python object
overhead; the index-size limit is not a process-memory guarantee. Neither this reader nor the CPU
oracle proves native pinned-memory/GPU allocation bounds or direct-I/O readiness.

## Explicit Python APIs

```python
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.chunk_runtime import run_chunked_reference

# matrix is an existing ProgressiveQuantizedMatrix; x has original column count.
# The destination MUST NOT exist; its parent must exist.
write_chunked_container("model-v2", {"layer.q": matrix}, max_packet_bytes=256 * 1024,
                        metadata={"experiment": "chunk-reference"})

with ChunkedContainerReader("model-v2", max_packet_bytes=256 * 1024) as reader:
    result = run_chunked_reference(
        reader.layout("layer.q"), x, prefix=4,
        read_chunk=lambda stage, chunk: reader.read_chunk("layer.q", stage, chunk),
        available=lambda stage, chunk: reader.available("layer.q", stage, chunk),
    )
    y, effective_prefix = result.output, result.effective_prefix
```

`matrix_metadata={matrix_id: {...}}` attaches a user object to its catalog and emitted records.
`reader.manifest` returns a deep copy; `reader.layouts` is a read-only mapping of frozen layouts.
Use a context manager to close descriptors. Metadata/layout errors are `ChunkContainerError`
(a `ValueError` subtype); an existing output directory raises `FileExistsError`. Low-level writer
I/O errors propagate. The writer reserves a new private directory, opens outputs exclusively,
and writes the manifest last. It is **not crash-atomic/durable**: a failed write can leave an
incomplete directory for inspection. It never overwrites or removes an existing destination.

The reference executor preflights whole-stage availability, then accumulates into a distinct
candidate output. Only complete stages commit. Expected optional read/CRC/codec failure discards
the entire candidate stage; missing optional coverage performs no reads for that stage. Base,
metadata/file-identity, arithmetic and unexpected callback errors remain fatal. Bias is added
once. The result reports `target_prefix`, `unavailable_residual`, or `invalid_residual` with the
matrix-wide effective prefix. It never labels partial-stage output as a complete prefix.

`logical_bytes_read` counts payloads returned by the callback, even if subsequent decode fails;
it cannot count physical reads or bytes consumed before a callback raises. `committed_logical_bytes`
counts only committed stages. `computed_chunks` includes subsequently discarded contributions;
`discarded_chunks` counts computed chunks of the abandoned stage. Native physical/H2D/wasted-byte
instrumentation remains C6–C8 work. The CPU oracle materializes a local FP32 chunk, not a whole
stage; offline `reassemble_chunks` deliberately allocates whole stages and is not a runtime API.

Validation: `make test smoke golden-check`; focused tests are `test_chunk_codec.py`,
`test_chunk_runtime.py`, `test_chunk_container.py`. All-prefix numerical tolerance stays
`abs(error) <= 2e-4 + 2e-4*abs(reference)`. CPU results are functional evidence, never NVIDIA
throughput or real-model quality evidence.
