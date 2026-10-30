# Spec: bounded chunked container execution

Status: approved by the user ("devam", following the explicit approval question).
The implementation plan/task list is approved; implementation proceeds in the recorded order.
C1–C7 are implemented: Python reference, native v2 reader and serial transactional GPU execution
(`FORMAT_V2.md`). Checkpoint C passes on RTX 4090, including allocation accounting and fault tests;
see `HANDOFF.md` for evidence. C8 matched synthetic measurements and C9 recovery are recorded in
`HOST_BASELINE.md` / `HANDOFF.md`; production/model acceptance gates remain open.
This is one capability: execute a progressive matrix whose whole stage exceeds a packet-buffer
budget. It builds on D-031 and `aede20c`; it is not a live scheduler/cache or real-model milestone.

## Objective and assumptions

Store and execute tile-aligned pieces without allocating a whole matrix stage in runtime RAM or
VRAM. Keep the quantizer, signed-int2 codes, FP16 scales and four ordered residual stages unchanged.
The first consumer is synchronous batch-one native Linux/CUDA GEMV, with Python as the independent
offline encoder and numerical oracle. Mac tests remain functional evidence only.

Approved scope:

- Introduce an opt-in container/index v2. Existing v1 bytes, APIs, default writer and tests remain
  unchanged; old readers must reject v2 rather than interpreting chunks as whole matrices.
- First support `128x128` tiles, positive group sizes dividing 128, and one contiguous tile row
  per chunk. A chunk may contain several adjacent tile columns. No cross-row aggregation yet.
- Use one matrix-wide committed prefix. A failed optional chunk discards the entire in-progress
  stage, even if other chunks succeeded. Per-chunk mixed precision is deliberately deferred.
- Default packet capacity is 256 KiB, configurable in 4096-byte multiples. This is a correctness
  default, not a measured optimum or a total-memory limit.
- No additional dependencies, new CUDA kernel algorithm, async overlap, eviction cache, PyTorch
  binding, trained-model download or active-KV paging in this capability.

## Compatibility and file contract

Keep the directory names `manifest.json`, `index.bin`, `boot.pack`, `base.pack`, `refine-N.pack`.
The new writer emits `format = "harpq-container"`, `format_version = 2`; the binary index keeps
`HARPQIDX` and the `<8sHHI` header but declares version 2, flags 0. Length-prefixed canonical JSON
records and 4096-byte packet alignment remain. Canonical nonempty packs have zero-padded tails.
The default v1 writer must not silently switch formats. Conversion writes a new destination and
never modifies source packs. No in-place or automatic downgrade is provided.

The v2 manifest adds a bounded `matrices` catalog. Each entry declares `id`, `original_shape`,
`padded_shape`, `tile_shape`, `group_size`, `total_stage_count`, `chunk_tile_columns` and `user`.
Padding is the minimal multiple of 128 in each dimension; stage count is 1–4 (default four).
Matrix IDs are unique opaque strings, not paths. The catalog makes complete tile coverage
checkable even when optional records are absent. Preserve the existing finite-JSON user metadata.

The index retains the v1 record fields: id, stage, pack, offset, length, CRC32C, dependencies,
optional and metadata. Progressive chunk metadata declares:

- `codec = "harpq-progressive-chunk"`, `codec_version = 1`;
- matrix ID, stage index, chunk index, tile row, first tile column and tile count;
- `scale_dtype = "float16-le"`, local scale shape, code byte count and user metadata.

Names use `matrix_id + ":chunk:" + chunk_index + ":stage:" + stage_index`; these are opaque IDs,
never filesystem paths. Validate redundant coordinates/counts against the catalog-derived layout.
Enumerate chunks by increasing tile row, then increasing first tile column. Within each pack,
order records by matrix ID then numeric chunk index, not lexical sorting of numeric ID suffixes.
Do not infer execution order from arbitrary record order in an input file.

Reuse the existing 20-byte stage payload encoding (`HQSTAGE\0`, codec version 1, global stage
index, local code byte count, local scale count). Only the v2 chunk codec interprets its geometry
locally; a v1 matrix descriptor never acquires this new meaning. Codes are local matrix row-major
signed-int2 bytes, not concatenated tile blobs. Scales are local
`[1, tile_count, 128, 128/group_size]` in the existing order. Offline encoding extracts existing
quantized codes and raw FP16 scale bits without requantization. Reassembling all chunks must give
bit-identical v1 codes/scales and dequantized weights, including edge padding.

## Deterministic layout and budget

For group size `g`, each full tile contributes `4096 + 2*128*(128/g)` bytes per stage. For `t`
adjacent tiles, `logical_bytes = 20 + t*tile_bytes` and
`physical_bytes = ceil(logical_bytes/4096)*4096`. Choose the largest positive `t` fitting the
configured physical capacity, capped by the matrix's tile-column count. Start a new chunk at each
tile-row boundary; the final chunk of a row can be shorter. The same layout applies to every stage.
Checked integer arithmetic precedes allocation. Reject a budget that cannot hold one tile.

For `g=32`, these are arithmetic examples, not SSD measurements; the matrix must be wide enough:

| Physical capacity | Maximum tiles | Logical bytes | Physical bytes | Padding ratio |
| --- | ---: | ---: | ---: | ---: |
| 8 KiB | 1 | 5,140 | 8,192 | 1.594 |
| 64 KiB | 12 | 61,460 | 65,536 | 1.066 |
| 256 KiB | 51 | 261,140 | 262,144 | 1.004 |
| 1 MiB | 204 | 1,044,500 | 1,048,576 | 1.004 |

Small matrices and row tails can exceed the project's 1.2 read-amplification goal. Do not drop
those cases or claim the goal from the full-chunk examples. Record whole-workload byte ratios.
Runtime does not silently repartition a pack whose stored chunks exceed its configured capacity;
reject it with an explicit budget error and require offline repacking.

## Dependency, failure and commit contract

Every base chunk covering the padded matrix is required. Stage `s>0` of chunk `c` depends exactly
on stage `s-1` of that same chunk; the chain closes over all earlier stages. Missing base records,
duplicate/overlapping coverage, out-of-grid coordinates, inconsistent layouts or orphan residuals
are malformed input. Optional records may form shorter per-chunk prefixes, but runtime commits
only the longest prefix complete for the entire matrix. Missing residual packs degrade normally.

Opening preserves D-031's mandatory index/present-pack SHA checks, bounded metadata, safe regular
file opens and immutability precondition. An existing hash-invalid optional pack fails opening;
it is not a recoverable cache miss. Startup still scans all present packs with bounded buffers.
Legacy unpadded behavior belongs to v1 only: canonical v2 direct extents must fit padded pack sizes.

Execution visits stages, then chunks in canonical order:

1. Preflight descriptors/availability for every chunk of the next stage. If optional coverage is
   incomplete, return the previously committed prefix without reading that stage.
2. Initialize a candidate output from the committed output (bias for the base). For each chunk,
   read/CRC/codec-check one packet, upload it, and add its contribution only to the candidate rows.
3. Commit by exchanging candidate/committed outputs only after all chunks and consumers finish.
   A runtime optional read/CRC/codec failure discards the candidate and all dependent stages.
   Never expose a partially advanced output as a complete 4/6/8-bit prefix.

Base failure returns no successful result. CUDA errors remain fatal, not quality fallback.
Backpressure is retryable, not a reason to drop precision. Output bias is applied once, not once
per chunk. Input subviews use the global column offset and valid edge width; output writes use
the global row offset and valid edge height. Padding must never read past the input/output arrays.

## Runtime interface and ownership

The opt-in chunked entry point does not change `RunContainerGemv`. It is declared in
`harpq/chunked_container_gemv.hpp` and provided by `HARPQ::chunked_container_gemv`:

```cpp
// Synchronous; the caller selects the CUDA device. Empty bias means zeros.
ChunkedGemvResult RunChunkedContainerGemv(
    const ChunkedContainerReader& reader, const std::string& matrix_id,
    const std::vector<float>& input, std::size_t prefix,
    const std::vector<float>& bias = {}, std::size_t max_packet_bytes = 256 * 1024);
```

Use C++17 exceptions for invalid metadata, shapes/budgets and fatal execution errors. Successful
results include output, effective matrix-wide prefix and a typed target/unavailable/invalid stop
reason. Validate finite FP32 input/bias, exact shapes and prefix range before GPU work.

One registered host slot and one pooled GPU slot each remain bounded by `max_packet_bytes`.
Reuse D-029's owned consumer stream and completion-before-reuse rules. A chunk is a local matrix
for the existing GEMV launch. Keep distinct kernel input-bias/output storage: use committed and
candidate output vectors plus bounded row scratch, not undocumented in-place aliasing. All
consumers finish before returning or recycling packet memory. No cross-owner stream shortcut.

Runtime weight staging and codec validation must be O(packet capacity), independent of matrix
area and total stage bytes. Input/output vectors remain O(rows+columns); metadata remains bounded
by explicit reader ceilings and grows with chunk count. Report those separately, including host
validation copies and output rollback buffers. The packet budget is not a total RAM/VRAM guarantee.
Offline quantization and the test oracle may hold complete matrices; that must not be mistaken for
the runtime memory contract. No promise of fitting a particular 7B/MoE model follows from this spec.

Account for read count, physical bytes returned, logical payload bytes read, H2D bytes submitted,
logical bytes in committed stages, discarded-stage work, and host/device packet capacities.
Startup hash bytes/time are separate. Storage amplification uses physical/logical-read bytes;
physical/committed bytes additionally exposes wasted fallback work. Do not hide failed reads or
rolled-back chunks in a successful-prefix denominator. Trace v2 is unchanged and not connected
to this new execution path yet.

## Structure, stack and style

- Existing Python 3.11+/locked NumPy offline code and unittest; C++17/POSIX reader; CUDA 12.0,
  GCC/G++ 12 and sm_89 on the RTX 4090 host. Reuse pinned libraries; no new dependencies.
- Keep `src/harpq/matrix_codec.py` and v1 interfaces stable; add explicit chunk codec functionality
  beside them. Share validated byte-envelope helpers only where that does not alter v1 behavior.
- Native public types belong under `native/include/harpq/`, implementations under `native/src/`;
  keep JSON types and codec helpers private. Follow existing PascalCase C++ functions and typed
  result/error conventions shown above, snake_case Python and descriptive unittest names.
- Add Python tests under `tests/`, native probes under `native/tests/`, real-file differential
  checks under `scripts/`; use existing CMake/Makefile gates. Keep generated packs in ignored
  temporary/build directories. On acceptance, record the decision in `docs/DECISIONS.md` and the
  exact v2 wire contract beside `docs/FORMAT.md`; label only verified milestones implemented.

## Verification commands

Mac reference gate with the existing bundled environment:

```sh
make test smoke golden-check PYTHON=/Users/ilkergalipatak/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
```

Linux, from a new isolated checkout using the existing locked environment (not the primary repo):

```sh
mkdir -p build/chunk-evidence build/chunk-scratch
PYTHONPATH=src /home/ilkergalipatak/projects/harp-q/.venv/bin/python -m harpq.cli profile-host \
  --output build/chunk-evidence/host.json
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/chunk-scratch" make check \
  PYTHON=/home/ilkergalipatak/projects/harp-q/.venv/bin/python \
  NATIVE_BUILD_DIR=build/chunk-cpu NATIVE_CUDA=OFF NATIVE_IO_URING=ON
cmake -S . -B build/chunk-cuda -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DHARPQ_ENABLE_CUDA=ON -DHARPQ_ENABLE_IO_URING=ON \
  -DCMAKE_CXX_COMPILER=g++-12 -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DPython3_EXECUTABLE=/home/ilkergalipatak/projects/harp-q/.venv/bin/python
cmake --build build/chunk-cuda --parallel 4
HARPQ_DIRECT_IO_TEST_DIR="$PWD/build/chunk-scratch" \
  ctest --test-dir build/chunk-cuda --output-on-failure
git diff --check -- . ':!AGENTS.md'
```

These gates passed as recorded in `HANDOFF.md`; C8 measurements are in `HOST_BASELINE.md`.
Scoped sanitizer commands are also recorded there. Mac CMake remains unavailable; direct
Clang ASan/UBSan can validate new CPU code there. CUDA-ON tests cannot silently skip. The known
CUDA memcheck launcher failure remains unresolved, not passing evidence.

## Success criteria and testing strategy

- Test-first deterministic unittest cases prove layout boundaries, exact extracted/reassembled
  codes/scales, canonical byte output and full metadata round trip. V1 fixtures and behavior stay
  unchanged; v1 readers reject v2 and v2 execution rejects v1 rather than reinterpreting it.
- Real Python-written v2 files feed CPU and GPU tests at every prefix. Cover multiple matrices,
  Unicode IDs, one/two-dimensional padding, row/column offsets and capacities smaller than a full
  stage. Include `1x1`, `3x129`, `129x7`, `257x4097` and a wide multi-chunk case such as `129x32769`.
- CPU reconstruction is bit-identical to v1. CUDA output must retain the existing predeclared
  tolerance `abs(error) <= 2e-4 + 2e-4*abs(reference)` for all tested prefixes, bias/no-bias and
  deterministic cancellation-heavy inputs. If column partitioning violates this bound, revisit
  accumulation; do not silently relax tolerances or claim bit-identical GEMV arithmetic.
- Missing optional chunks at first/middle/last positions, shorter per-chunk prefixes, runtime
  CRC/codec failures after several successful chunks, and required-base failures prove full-stage
  rollback. Mutating away the commit barrier must fail a test. A later stage cannot bypass a gap.
- Negative tests cover integer overflow, unknown versions, duplicate/missing/out-of-range coverage,
  mismatched geometry/dependencies, nonfinite values, alignment/bounds, symlinks, changed files,
  checksums and reader resource ceilings. Existing v1 negative/security tests remain passing.
- Instrument runtime allocation sizes/counts to prove weight staging depends on capacity rather
  than full-stage size. Test undersized caps, failed allocations and transfer/facade lifetime.
  Distinguish metadata/activation/test-oracle allocations from weight staging; do not infer this
  property from process-wide free-memory snapshots alone.
- On Linux, after correctness, compare 64 KiB/256 KiB/1 MiB caps on the same synthetic matrices and
  requested prefix with integrity enabled. Record source, hardware, filesystem, shapes, group
  size, chunk counts, startup versus execution, warm-up, repetitions, byte counters and ranges.
  Include row tails; report amplification failures honestly. This characterizes coalescing costs,
  not TTFT, optimized-W4 acceptance, overlap, novel quantization or real-model quality.

## Boundaries and approval question

- Always: preserve v1, validate before use, cap buffers explicitly, retain checksums and completion
  ownership, add failing tests first, and update HANDOFF with verified facts and remaining work.
- Ask first: a different precision/fallback policy, format changes beyond this proposal, new
  dependencies, removal of SHA checks, model downloads, system changes, merge or GitHub publication.
- Never: requantize while claiming lossless repacking, expose partial-stage output as a global
  prefix, grow buffers silently, page active KV to SSD, commit weights/packs/secrets, overwrite
  user edits or present Mac timings as NVIDIA performance.

The user approved the opt-in v2 layout, initial 256 KiB packet cap and whole-stage rollback policy.
The user also approved the implementation plan/tasks in `tasks/plan.md` and `tasks/todo.md`.
The 256 KiB choice can later be tuned by measurement without changing the
serialized meaning; per-chunk adaptive precision would require its own quality/runtime contract.
