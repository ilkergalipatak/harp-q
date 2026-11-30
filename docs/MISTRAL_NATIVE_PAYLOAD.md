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

### Live client of the eight-page candidate

`launch_qcompact.py layer-client-identity` runs the actual layerwise prompt
prefill and eight-page decode, with just the first WikiText development prompt
and four greedy emissions (or EOS), in separate 2 and 4 GiB no-swap scopes.
Use the same paths, offline environment, eight threads and fresh study directory
as [layer prefill](MISTRAL_LAYER_PREFILL.md#reproduction-without-downloads).
Append `--client-library /absolute/path/to/libclient.so --client-sha256 SHA256`.
For the established WSL build the SHA-256 must be
`10c02960cc872015aae7e037f7f02fcd596fefeb8f5ca0330984557881a4464f`.
The worker calls the library after its last token, with weights, KV and CUDA
context still live. A lightweight parent verifies kernel-supplied sender PID
and UID, cgroup, executable, physical CUDA UUID and the causal token stream.
WSL identity sends no allocation challenge; a passing result has **no**
whole-client VRAM cap. The allocator fraction is never promoted to one.

For a separately admitted native RTX 4090, `layer-client-cap` additionally
requires the tested binary hash, exact full UUID in `CUDA_VISIBLE_DEVICES`,
and an existing private native MPS endpoint visible inside the sandbox. Its
server must already have a 2560 MiB cap; do not start/reconfigure it from
this procedure. The exact model PID must be its sole live client. The same
CUDA context must pass 16 MiB / reject 2561 MiB / pass 16 MiB. WSL refusal
is intentional. Neither mode downloads weights or runs an external clock.

After both jobs finish, in the study directory, seal
`g{2,4}-client-wiki/{client,result,scope-start,scope-end}.json` with
`sha256sum` into a fresh `receipts.sha256`. Run
`scripts/audit_micro_client.py STUDY LAYER_REFERENCE identity|cap LIB_SHA`
via the project Python interpreter. This checks the complete scores and
selected-page archive against the previously sealed reference, as well
as both host scopes, emitted IDs and weight traffic. Preserve failed scopes.
The Q4_K_M controller and independent cold-weight admission are separate
requirements before any native external speed comparison.

For a matched **WSL identity check only**, follow both HARP scopes with
two cold Q4_K_M scopes, 2 then 4 GiB. Use the existing
`scripts/anchor_client_scope.sh identity-q4-own q4 GIB 4 ...`, piping
only the registered HARP prompt request into stdin. The exact Q4 binary,
14 offloaded layers, token horizon, GGUF, own-history mode, and input SHA
are fixed. Do not reset page caches globally. Compare Q4's own history
across budgets; do **not** demand that different quantizers pick the same
tokens. Put separate outputs under `STUDY/q4-{2,4}`, seal their raw JSON
in `q4-receipts.sha256`, then add `--q4-seal PRIVATE_WEIGHT_SEAL_JSON`
to the audit above. The candidate was not equivalently cold-qualified;
do not compare these process times.

### Result: actual candidate and actual Q4 client identified on WSL

Four fresh, non-overlapping model processes on the same RTX 4090 GPU 0
(WSL2/ext4, driver 610.88, batch one, eight threads). The kernel sender,
live executable, cgroup and CUDA UUID were verified independently of Torch.
Both host limits had zero swap and no OOM. No new weights, data or native
MPS setup. The prompt was identical, but **each** engine fed back its own IDs.

| Engine | Greedy IDs at both host budgets | Observed cgroup peak bytes, 2 / 4 GiB |
| --- | --- | ---: |
| HARP eight-page layerwise worker | 1067, 28725, 693, 4226 | 2,100,576,256 / 3,765,346,304 |
| llama.cpp Q4_K_M, 14 layers offloaded | 1067, 28725, 24970, 11587 | 2,147,483,648 / 4,294,967,296 |

The complete HARP score/selection archives matched their authenticated
pre-witness SHA-256 at both caps. Four tokens are not a new language-quality
test. All four client cap fields are null. The external Q4 file was privately
cold-verified; the current HARP package did not have the corresponding
cold-copy qualification. **No external latency or whole-client VRAM claim.**
WSL and Mac audits of the [receipts](evidence/mistral-current-client.sha256)
were byte identical, result `c987fe6387b999371fbef7080591c95e7db4dc976d095fd363d048687ebe52a5`.
Source `013a215`, WSL `qconfirm.935ocF/micro-client-wiki-v1`; Linux 1,081
Python tests passed, including the real Linux credential channel. Next:
authenticate both cold weights and actual clients with the **same**
preconfigured 2,560 MiB native cap before opening the external timing study.

### Private cold-file qualification (not a clock)

Freeze the model, four-token WikiText request, physical GPU 0, two host
budgets, previous Q4 executable and order as in the identity run. Change
one condition on HARP: clone the 877 files of the actual eight-page
candidate to fresh private inodes. Never evict a shared original or drop
system-wide caches. Reuse Q4's sealed private GGUF; recheck it in fresh
processes. No downloads, tuning, replacement of failed scopes, or speed
inference. This tests the guest filesystem page cache, **not** Windows,
controller or NAND cache state.

- Run the inventory command above with `--private-harp NEW_ABSOLUTE_DIR`
  instead of `--verify`; pin its printed inode-seal SHA before launching.
  It copies 5,912,998,326 B plus metadata; the Q4 file is not recopied.
- Add `--cold-fixture DIR --cold-seal SHA` to the two-budget HARP client
  launcher. Only the private model and its worker aliases are mounted.
  The supervisor verifies each visible input is read-only and has the
  sealed inode. After hashing every copy, evict only that copy's pages.
  A second, separate `mincore` census must find zero resident pages in
  **every** file immediately before launching the actual client.
- Run the two Q4 identity scopes and audit exactly as above, passing the
  same two cold-fixture options to the audit. Require unchanged complete
  HARP score/selection archives, independent own-token parity within
  each engine, no OOM/swap and zero final guest residency in both arms
  at both caps. Keep each scope receipt. No HARP/Q4 timing decision on WSL.

The first WSL scope (`micro-cold-client-v1/g2-client-wiki`) stopped on a
Python import error in the lightweight supervisor, **before** a model PID
or page census existed. Preserve the failed scope. A fresh execution in
`micro-cold-client-v2` reuses the already sealed independent inodes
(`aa534bb2c3c1bed316e6ec3a4aac8f90bcba8d5319763b5d924b379eb9d02a39`)
and the unchanged prompt, policy and thresholds, with only the supervisor
import fixed. Never backfill the failed scope from the new one.

### Result: both actual engines started with zero guest-resident weight pages

WSL2/ext4 on the single RTX 4090 GPU 0, driver 610.88; actual
eight-page layerwise HARP worker (Torch 2.7.1+cu126) and the existing
14-layer-offload Q4_K_M client, batch one, eight threads. Four successful
fresh scopes with no swap or OOM. Each received the same 16 input IDs
and generated its own four tokens without an extra warm-up.

| Actual client | Files / bytes authenticated | 4 KiB pages | Resident before eviction (2 / 4 GiB) | Resident after eviction (2 / 4 GiB) |
| --- | ---: | ---: | ---: | ---: |
| Eight-page HARP-Q | 877 / 5,912,998,326 | 1,443,625 | 1,437,308 / 28,561 | **0 / 0** |
| llama.cpp Q4_K_M | 1 / 4,368,439,488 | 1,066,514 | 783,248 / 391,852 | **0 / 0** |

Before launching HARP, the supervisor identified 941 read-only model
paths mapped to the 877 sealed inodes (64 additional views for grouped
base stages). The complete HARP score and selected-page archive matched
the prior reference in both scopes. Both engines reproduced their own
previous four-token output at both host caps. All four cgroup peaks
reached the configured limits; these peaks include fixture verification,
not just inference. **File-cache qualification passed; external latency
and native client VRAM enforcement were not measured.** Guest page
eviction does not force physical SSD or Windows caches cold.

Source `4db5763`; [seals include the preserved pre-launch failure](evidence/mistral-cold-clients.sha256).
Independent Mac audit of the GPU receipts, logits/selections and cold
censuses matched the WSL JSON byte-for-byte:
`8646d7ef3225c99862c26739b0e53152021e3777909062c013d1f630f8934de1`.
All 1,084 Linux unit tests passed without skips. Recreate private copies
and register fresh inode seals on native Linux; WSL seal identities are
not transferable. Recheck the cold state and actual-client 2,560 MiB
limit **on the same native run** before timing.

### Native matched admission: four clients on one registered server

This is a **runbook, not a measured native result**. Use a profiled native
Linux RTX 4090, the verified payload above, compatible SM89 dependencies
and the authenticated development reference (`REF=micro-layer-v1`).
Keep the pinned CRC helper and numerical admission checks; do not replace
expected outputs to accommodate a different build. Select the native device
by its full UUID. A private owner-only MPS endpoint must already be serving
that GPU with a 2,560 MiB limit, no other clients and adequate free memory.
Do not use a WSL seal, default MPS pipe, or start/reconfigure a server here.

Use absolute paths. Prepare a fresh `STUDY` under the masked experiment
root with `src/`, `rows.sha` and `leaf-queue.so`, plus the existing supervisor
panel/layout described in [layerwise prefill](MISTRAL_LAYER_PREFILL.md#reproduction-without-downloads).
Use that checkout, its model Python (`PYTHON`), the eight-thread offline
environment, and export `PYTHONPATH=src:scripts`. `BIN` contains the tested
`wire-control` and the **same** linked `libclient.so` used by both arms.
`HFIX` and `QFIX` below are new private directories, not Hugging Face caches.
On the target, outside timing:

```bash
set -euo pipefail
HSEAL=$("$PYTHON" scripts/micro_native_payload.py "$ANCHOR/packs" "$SWAP/grouped" \
  "$SHARED" "$SWAP/probe/result.json" "$LANG_STUDY/fit/maps.npz" \
  "$STUDY/rows.sha" "$GGUF" --private-harp "$HFIX")
QSEAL=$("$PYTHON" scripts/micro_native_register.py private-q4 "$GGUF" "$QFIX")
PROFILE="$STUDY/native-profile.json"
PIN=$("$PYTHON" scripts/micro_native_register.py register "$HFIX" "$QFIX" "$BIN" "$PROFILE")
WITNESS=$(sha256sum "$BIN/libclient.so" | cut -d' ' -f1)
"$PYTHON" scripts/launch_qcompact.py layer-client-cap "$ROOT" "$STUDY" "$SWAP" \
  "$LANG_STUDY" "$ANCHOR/packs" "$SHARED" "$CRC_LIB" "$FUSED_LIB" \
  --client-library "$BIN/libclient.so" --client-sha256 "$WITNESS" \
  --cold-fixture "$HFIX" --cold-seal "$HSEAL" --native-profile "$PROFILE" "$PIN"
```

For Q4, set the Bash array `HIDDEN` to **five distinct original source
directories** to mask (model/oracle, development data and pack sources).
Keep the private copy, binaries, output and MPS endpoint outside them.
Use a private existing `TMPDIR`. The supervisor sends *only* the HARP
prompt, not HARP's next tokens; Q4 validates its SHA before decode:

```bash
for g in 2 4; do
  "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["request"],end="")' \
    "$STUDY/g${g}-client-wiki/client.json" |
    bash scripts/anchor_client_scope.sh cap-q4-own q4 "$g" 4 "$QFIX" "$BIN" \
      /dev/null "$CRC_LIB" "$FUSED_LIB" "$STUDY/q4-$g" "$QSEAL" \
      "${HIDDEN[@]}" "$PROFILE" "$PIN"
done
(cd "$STUDY" && set -C && sha256sum g{2,4}-client-wiki/{client,result,scope-start,scope-end}.json > receipts.sha256 &&
  sha256sum q4-{2,4}/raw.json > q4-receipts.sha256)
"$PYTHON" scripts/audit_micro_client.py "$STUDY" "$REF" cap "$WITNESS" \
  --q4-seal "$QFIX/seal.json" --cold-fixture "$HFIX" --cold-seal "$HSEAL" \
  --native-profile "$PROFILE" "$PIN"
```

Registration binds the Linux boot, kernel, physical GPU, private pipe
and server lifetime, both inode seals and the witness/Q4 executable hashes.
All four actual clients must match that registration, with the witness
mapped executable in the live model PID, the same MPS limit, cold guest
weight pages and unchanged per-engine results. A reboot/server restart
invalidates the registration. Preserve failed outputs; never complete an
old series with replacement scopes. A pass only opens the separate external
timing study; neither admission durations nor synthetic tests are speed results.

**Verified boundary (not native admission):** on WSL2 kernel
`6.6.87.2-microsoft-standard-WSL2`, source `5202881`, real registration,
HARP cap launch and Q4 cap launch each refused before producing a profile
or model output. The offline auditor rejected relabeling the four existing
WSL identity receipts as cap receipts. Replaying their original identity
comparison reproduced `8646d7ef…934de1` byte-for-byte. Linux: all 1,089
Python tests passed, including observing an actual executable mapping in
procfs. See the [raw log and replay hashes](evidence/mistral-native-preflight.sha256).
The native Ubuntu SSH endpoint timed out; no native profile, measured cap,
new model/data download or latency comparison resulted from these checks.
