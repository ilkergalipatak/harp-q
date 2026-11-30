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
