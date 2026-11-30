# What is a fair static baseline for these six Marian projections?

Separate from the registered [dynamic cache clock](MARIAN_CACHE_CLOCK.md).
Do not substitute periods or run anything on GPU 0 during that clock. No
new text or assets. Keep the six calibrated band IDs [0,4,0,3,5,3] and
all 256 WMT sources. The dense static quality control is already known.
Measure the following two **different deployments** instead of treating
theoretical traffic as a physical static baseline.

1. **Cold per sentence, same code cache.** At both narrow and wide budgets
   use the same verified direct reader, code arenas and split linear
   arithmetic as the dynamic worker; choose the fixed band without an
   activation energy scan or a device-to-host selector. Predict precisely
   six 40 KiB reads and six 32 KiB H2D copies per nonempty sentence, then
   all GPU hits; neither a new band nor a refetch on subsequent steps.
2. **Fold once at admission.** In this existing prototype the W4 matrices
   of the six fc2 projections already reside in unpacked FP32 on device.
   A serious static comparator can incorporate each calibrated W6 column
   band **before** uploading that one matrix. Authenticate the two selected
   HQRA frames per layer, reconstruct on CPU, and keep only one dense
   FP32 matrix per layer on GPU: 24 MiB for all six, not 24 MiB of
   incremental codes. Charge six 40 KiB optional reads **per worker**,
   not per sentence, and the complete host→device matrix uploads. Require
   zero optional reads/copies in decode. Don't describe this as a general
   solution for models whose base matrices don't fit, or as HARP-Q's
   adaptive path. Other model transfers and KV are outside this fc2 bill.
3. **Qualification, not a clock:** one free and one teacher worker per
   deployment/capacity (six distinct 4 GiB/no-swap GPU 0 processes).
   Mount no oracle or held-out outputs. Externally compare all six folded
   matrix hashes against independent dense W4/W6 weight assembly. Missing
   optional file must retain W4 and cannot qualify as a full W6 admission;
   corrupt bytes must not be silently accepted. For both deployments
   require every free ID and cap flag vs the old dense static WMT oracle;
   for teacher, compare all 18,215 top-1s and report max/mean absolute
   target-NLL differences vs dense full-sequence static (limits 5e-4 /
   1e-5 nat). Report divergences, don't change calibration or tolerances.
   Seal ID/receipt/range/memory records at runtime. Only after parity may
   the static workers enter a *new* paired latency study. No claims from
   comparing wall times across independent jobs.

## Result: static needs much less transfer; dynamic's small quality gain persists

All **six** GPU 0 workers passed. For narrow, wide and folded static, all
256 free translations **and their stop flags** matched the archived dense
static reference (17,169 steps, versus dynamic's 17,464). Each physical
teacher path matched all 18,215 dense top-1s. Maximum / mean absolute
target-NLL error: 2.85e−5 / 1.30e−6 nat for either cache; 2.97e−5 /
1.30e−6 folded. These are tolerances, not bit-identical dense losses.

| Fixed-band implementation | Optional file at admission | Six folded matrix uploads | Optional file / code H2D during each full panel |
| --- | ---: | ---: | ---: |
| Cached, either budget | 0 B | Not used | 60 / 48 MiB |
| Folded before upload | 240 KiB | 24 MiB | 0 / 0 B |

The cached counts were **1,536 actual cold reads and 1,536 code uploads**
per worker, followed by GPU hits. The folded path authenticated six
40 KiB extents **per worker** and uploaded six 4 MiB FP32 matrices; all
six SHA-256s matched separate dense W4/W6 assembly. No residual reader
or code slots remained during decode. The table concerns only decoder
fc2; it does not count the rest of the model or suggest zero total H2D.
The alternative works because those six base matrices already fit.

On the same 170 documents, dynamic minus physically folded static
teacher loss was **−0.001721 nat/target** (one-sided 95% upper −0.000859;
PPL ratio 0.998281, upper 0.999142). Cached static gave the same reported
values to this precision. Exact free IDs propagate the previously measured
+0.341 chrF2 points vs static; this is the **same** WMT panel, not an
independent quality replication. The [dynamic cache clock](MARIAN_CACHE_CLOCK.md)
compares to zero-cache dynamic. It cannot establish speed superiority over
either newly qualified static implementation. Here the observed tradeoff
is modest quality improvement in exchange for much more optional traffic.

RTX 4090, WSL2/ext4, driver 610.88, torch 2.7.1+cu126, batch 1,
4 GiB host limit/no swap, no OOM. Cgroup peaks 944,959,488–1,058,009,088 B;
PyTorch peak allocations 348,291,072–376,616,448 B. Source `ec42868`,
1,046 Linux Python tests passed. WSL recomputed the independent dense
matrix hashes before any worker; Mac replayed all six physical receipts
against those pinned hashes and the archived dense outputs (no weights
transferred). Both machines produced the [same result bytes](evidence/marian-static-physical.sha256).
Use `scripts/audit_marian_static.py STATIC_V1 --study WMT_STUDY
--ledger STATIC_V1/receipts.sha256 --matrices-sha MATRIX_REFERENCE_SHA`.
