# Can exact transport of the actual mandatory gate/up stream change the whole-model bill?

Register before observing encoded lengths. Use the existing WSL Mistral
coupled, learned-terminal and exact mixed static-twin files. The prior
[whole-model ledger](MISTRAL_ANCHOR_MATCHED.md) bills 16,382,951,424 B
gate/up and 6,851,395,584 B other serving-weight reads over nine steps.
Use the stock placement, including the jointly verified four down matrices
in their original stock form. No download, text, new calibration or timing.

* Split actual 8-stripe groups. For each gate/up role reuse the already
  frozen parent high-two-bit rANS conditioned on the Q4 zero point
  (same zlib-6 metadata, same bins). Encode each mandatory sign bit
  with the same rANS conditioned on its already acquired two high bits.
  Store protected low bits literally. Even-layer optional terminal
  stays literal and independently addressable, odd layers never buy it.
  Group frames have a fixed authenticated header, zero padding to 4 KiB,
  and their own catalog entry; a child binds its actual parent. Compare
  against raw when coding a stage costs more. Do not search parameters.
* Give the static twin the same transformed stage bodies in **one**
  aligned record, and also allow raw native / zlib-6 native plus,
  on even groups, a native high-two + low-two conditional rANS record.
  Choose by emitted size; verify reversible bytes against the original
  static twin, not inferred dimensions. No claim of optimal compression.
* Use the original `0 → 210 → 0 MiB` cache schedule with first-use
  fill: nine mandatory reads and six reads for an even terminal; static
  selected groups are bought six times and all others nine times.
  Both caches hold the **original** packed GPU representation, at the
  original fixed quotas (34 even, 16 odd static groups). No extra RAM
  cache, free preloading or assumed reduction in H2D. Charge a padded
  64-byte-per-frame index plus one 64-byte header each forward; common
  metadata needed for old decoding is held the same, not credited.
* Screen first: partition by (layer, original static cache membership),
  take the lower median group in each nonempty cell without examining
  weights. Store actual frames for this sample, reopen from disk, verify
  parent-only / parent+middle / complete even prefixes and exact static
  contents. Weight the measured costs by the cell population, **label
  as estimates**, and do not extrapolate sample identities into proof.
  At an estimated ≥3% of total stock serving-weight reads saved by
  HARP, run a complete 448-group size census and roundtrip. Otherwise
  stop this codec here. Both paths must beat the same denominator.
  Only ≥5% fewer **whole-model bytes** against stock *and* the fairly
  encoded static comparator in the census opens a comparative GPU
  performance experiment. Failure is still informative; no new model
  family or timing panel based on a favorable sample.

## Result on the existing WSL2 Mistral-7B-v0.1 artifacts

The 34-group stratified sample passed the screen: **4.3782%** estimated
reduction against the original path, **0.02444%** against the compressed
static twin. Independently reopened 119 real frames from disk. Then encoded
and decoded **448/448 groups** (32 layers, 8 gate/up stripe pairs per group);
each terminal-present group restored its original native Q4 bytes, each
terminal-absent group its original parent+middle endpoint. All 34 common
groups reproduced the sample's lengths, modes and source/wire hashes.
Eight substitutions, integrity and missing-dependency cases were rejected.

| Whole request, one prefill and eight decode forwards | Original transport | HARP split frames | Static compressed, original placement |
|---|---:|---:|---:|
| Gate/up stream including the respective format's index charges | 16,382,951,424 B | 15,364,669,440 B | 15,371,563,008 B |
| Other serving weights, unchanged | 6,851,395,584 B | 6,851,395,584 B | 6,851,395,584 B |
| **Total** | **23,234,347,008 B** | **22,216,065,024 B** | **22,222,958,592 B** |
| Saved vs original | — | 4.38266% | 4.35299% |

The new split/static padded indexes cost 73,728 / 32,768 B per forward.
All 224 odd static groups chose one record with factored stage bodies;
all 224 even static groups chose the native conditional two-plus-two coder.
Thus 1,018,281,984 B saved against stock becomes only **6,893,568 B
(0.03102%)** against the static codec. The registered 5%-against-both
gate failed. These are real encoded lengths billed on the recorded cache
schedule, **not new measured SSD, H2D, GPU latency, or language scores**.
The full census round-tripped one group at a time; it did not persist or
serve a new full model pack. No comparative GPU run or new asset download.
The [precision and cache frontier](MISTRAL_GATE_FRONTIER.md) separately
tests whether selective loading changes that conclusion.

### Verify on WSL

Use the Windows host's WSL2 `gate-transport.wJ5azr` directory, beneath
`elastic-host.6Bw2ZE`, not the offline native Ubuntu host. Four CPU workers
performed the encoding; no CUDA device was used by the census. In that leaf,
use the original Python/NumPy environment, its `anchor_codec` directory
and `rans.so`; `P` is the learned lane pack, `TWIN` the static twin
directory. See the [ledger](evidence/mistral-gate-transport.sha256) for
the frozen pre-result protocols, staged sources, artifact and index hashes.
First check the ledger from its parent; inside the leaf:

```sh
sha256sum -c --quiet source.sha256
sha256sum -c --quiet sample-frames.sha256
RECORD_PIN=2cc4dca37d66e1c7f3b7f8b6c89c99f21e9a1c3dfa59cf96cc03b225ed76a147 python price_gate_wire.py replay sample | cmp - sample-verified.json
RECORD_PIN=19c4033aa9f5cc26dfb065e00972014fc08e7ea3115210e2d9174c725689eab0 python price_gate_wire.py replay census | cmp - census-verified.json
python fault_gate_wire.py | cmp - faults.json
```

Sample replay reads physical prefixes before descendants. Census replay
recomputes both catalogs and the ledger from per-group receipts; it does
not pretend to reread 448 persisted compressed records. For full re-encoding
stage the pinned sources and inputs in a fresh directory, run
`price_gate_wire.py build sample` (stdout to `sample.json`), replay as above
to create `sample-verified.json`, then run `build census` with `SAMPLE_PIN`
equal to the latter's ledger hash (stdout to `census.json`). Do not replace
the originals. Private research framing only; public format unchanged.
