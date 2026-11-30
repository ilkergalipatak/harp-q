# What must move for the native Linux comparison?

Cloning Git restores source, **not** the scored eight-page Mistral worker's
inputs. The earlier private HQRA table is a different candidate. Do not
substitute its inputs or its timing for the worker verified in the
[layerwise study](MISTRAL_LAYER_PREFILL.md). No transfer is performed here.

The read-only `scripts/micro_native_payload.py` emits portable logical
names, byte lengths and SHA-256s from the already sealed manifests:

| Data | Files | Bytes |
| --- | ---: | ---: |
| Mandatory non-up prefixes and weight manifest | 677 | 3,913,913,741 |
| Permuted up prefixes, tables, optional pages and package manifest | 129 | 1,472,266,879 |
| Shared BF16 tensors and shared manifest | 68 | 524,828,349 |
| Policy/row index/selector map | 3 | 1,989,357 |
| External Q4_K_M GGUF | 1 | 4,368,439,488 |

The HARP candidate accounts for 5,912,998,326 B on storage, not resident
RAM or VRAM. Combined: 878 required data files, 10,281,437,814 B before
filesystem overhead, private cold-test copies, scratch, test panels or
software. No original BF16 shards needed to serve either arm; keep the
independent dense oracle on the existing source host. No unused higher
stages or duplicate unpermuted up projections in this list.

Run outside any benchmark (full verification reads over 10 GB):

```sh
PYTHONPATH=src:scripts python scripts/micro_native_payload.py \
  "$ANCHOR/packs" "$SWAP/grouped" "$SHARED" "$SWAP/probe/result.json" \
  "$LANG_STUDY/fit/maps.npz" "$STUDY/rows.sha" "$GGUF" --verify
```

Without `--verify` only the five small, sealed metadata files are read;
this is **not proof of payload availability**. With it, every listed file
must be regular, non-symlink at its final component, of the exact length
and content digest before any JSON is returned. No network, mutation,
credentials or automatic copying. Canonical emitted manifest SHA-256:
`214dbfaaa0e8670710d60fb343d761b9d5b25f445e2fe7cf1e5fabd298c0863e`.

After the 16 timing scopes closed, the WSL source host verified all
10,281,437,814 bytes with `--verify`. Its emitted manifest matched
the independent Mac metadata reconstruction's SHA-256 above. Archive
`qconfirm.935ocF/native-payload-v1/files.json`, verifier `417ccea`.
All 1,064 Linux Python tests passed, no skips. No model or dataset download
and no cross-host movement of weights in this verification.

For a native handoff, independently verify after transfer. In addition
to this data: bring the registered development/evaluation prompt IDs and
their seals **only to the supervisor**; rebuild the native SM89 GPU and I/O
libraries, verify numerical admission, then rerun the CPU suite. The WSL
GPU UUID/idle check is not a native runner; the live-client witness must
be wired to the *current* candidate and actual Q4_K_M client in a private
preconfigured native test environment. A Torch allocator fraction is not
that witness. Do not infer native MPS setup, total-client GPU residence,
an external clock or access to a second host from this inventory.
