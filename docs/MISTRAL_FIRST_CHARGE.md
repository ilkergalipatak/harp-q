# Mistral: RAM before the first eligible host packet

Follow-up: [apply the native consumer to real inputs, then switch
canonical HARP-Q prefixes inside the same graph](MISTRAL_LIVE_PROJECTION.md).

Resource diagnosis of the [fixed-start refusal](MISTRAL_RENEWED_CLOCK.md).
Why was the process near memory.high **before it could cache even one
extent**? Which part of the charge varies between fresh processes? How
much of this is actually accounted for by the existing model scratch?

Two sequential fresh user scopes on RTX 4090 GPU 0, WSL2/ext4, same
Mistral-7B-v0.1, row 4, batch 1, original 16-token FP32 prefill, TF32
off. Observe the existing startup-scratch renewal and direct/authenticated
reader; no extra ballast, page discard, prewarming, changed precision,
other GPU, new input, model download, or speed claim. Same 1,472/1,536
MiB memory.high/max and no swap; sampled board cap 2,560 MiB.

The observer starts in the worker after Python and its small measurement
dependencies have loaded, before importing the model stack. It preserves
the ordinary transitive import order. It samples at explicit package
returns, either side of model-skeleton construction, before/after
startup scratch renewal (model setup vs prefill), the first decoder layer
return, and immediately before/after the first eligible extent read.
The extent is layer 16's down projection, 33,030,144 B. Stop **after**
the real digest-checked direct read, **before** copying into the RAM
cache, sending that extent to the GPU or completing prefill. No logits,
decode times, or new quality comparisons are expected.

Keep signed cgroup differences for current, anon, file and kernel;
report rather than hide the residual (these snapshots are not atomic).
Shmem and file_mapped are *subsets*, not extra charges. The process RSS
and redacted per-mapping RSS totals are a different view, not numbers
to add to the cgroup charge. File charges can cover unmapped pages;
mapped library RSS does **not** establish that those pages were charged
to this scope. Track model common/gate reads separately from guest
process read_bytes. Query owned scratch/slot residency without touching
the pages; the four-slot inventory does not yet exist inside the base
projection constructor.

The original observer in `first-charge.2NeH4O` stopped in that constructor:
it assumed the derived class had already installed the parent slots.
Exit 1; seven phases and no first-extent sample. Keep this failed
instrumentation receipt; never treat it as an experimental result.
The corrected observer distinguishes *not yet installed* from zero
resident pages, and requires all four real slots from prefill onward.

## Results on the real graph

Both corrected scopes stopped at the intended boundary. Rounded values
below are MiB of cgroup charge, not GPU or process RSS.

| Boundary | First process | Second process |
|---|---:|---:|
| Python worker entry | 30.2 | 23.0 |
| Normal model imports complete | 744.1 | 458.0 |
| Immediately before/after skeleton | 886.4 / 888.4 | 588.6 / 589.9 |
| Prefill starts | 990.7 | 682.5 |
| Decoder block 0 returned | 1,472.0 | 1,168.5 |
| First eligible extent verified, still no RAM retention | 1,472.0 | 1,173.8 |

At that last boundary the second process had **312,619,008 B less**
charge. File: −309,190,656 B; kernel: −3,829,760 B; anon:
+159,744 B; unassigned sampling remainder: +241,664 B. Shmem was
138.0 MiB in both. The first scope already had 645 high events at the
end of block 0 (657 by exit); the second had zero. No max/OOM. Process
anonymous RSS rose by about 364 MiB during block 0 in **both**; this
recurring first-use cost does not explain the between-process gap.
The model-skeleton interval itself added only about 1–2 MiB net in
these two traces. This does not establish the cost of all model setup.

Both runs had identical model ledgers: 152 common reads / 1,274,667,008 B,
364 gate reads / 1,012,924,416 B, 1,059,323,904 B cached **on GPU**, 0
cached in the optional host tier. Physical common scratch 48,168,960 B
and four parent slots 7,471,104 B in both. The last direct read added
exactly one call and 33,030,144 model bytes. Neither charged that GPU
cache to host RAM or wrote active KV to SSD. Board sample peak 2,212 MiB
in both. Independent report SHA-256:
`f48c4898d784c3e842175af0036792826584f77d2d9da7b53e51441c710b1985`.

## Which files change during imports?

Separate, import-only normal Python processes in the same WSL environment
(PyTorch 2.7.1+cu126, Triton 3.3.1, Transformers 4.51.3). No model
forward and no initialized CUDA context. Preserve system caches. Use
read-only, non-prefaulting mappings and mincore on all 31 user-owned
regular shared libraries ≥1 MiB from the registered torch/lib, triton/_C,
and NVIDIA wheel trees (4,678,244,733 file bytes). Verify inode, owner,
size and mtime; include/exclude exact bitmap pages and clip the file tail.
The observer's initial inventory/probe incurred 131,072 guest read bytes
in the first scope; later probes incurred zero. Keep probe I/O separate.

Across entry → imports in the first scope, **283,354,324 B** of new
payload pages appeared, zero disappeared; worker guest reads outside
the probes were **417,325,056 B**. The largest gains: libtorch_cpu
71,099,233 B, libcublasLt 69,923,344 B, libtriton 54,800,384 B,
libtorch_cuda 26,455,849 B. In the immediately following scope,
zero pages entered or left the observed files and guest reads were zero.
This measures **system-wide file page presence** and process guest
reads in these two import-only executions, not NAND, exclusive page
ownership, or per-file I/O for either earlier full-graph process.
No guarantee an arbitrary launch will have either of these cache states.
Do not prewarm in a different scope or omit the launch cost in a claim.

## Native proof: does this real extent require the ML framework on the consumer?

**No, for weight expansion of this one extent.** Offline, compile the
same pinned `thin_k_expand.py` from source for sm89 (Triton 3.3.1,
four warps, one CTA per program, fusion off, zero shared/global scratch).
Bind the artifact to the original index, input seal and independent vendor
FP32 tensor digest. The deployed test program is C++17 (G++ 15.2) using
the CUDA driver API; no Python, PyTorch, Triton or cuBLAS library mapped
inside the consumer. There is a small separate Python cgroup observer.
The offline compiler is a real build dependency, not evidence that
compilation is free. This cubin is not a portable GPU binary.

Two separate executions on GPU 0 using the existing 2,253,774,848 B
common pack. Each issued **one aligned O_DIRECT pread** at 699,392,000,
authenticated **33,030,144 B** (31.5 MiB), copied exactly those bytes
to GPU and expanded all **58,720,256** weights. Both returned the full
FP32 digest `60d2ba4b398688ac70a78f9cb15279b12e6a09abfc0b10682a991713e646dfc1`.
The verifier copied 234,881,024 B **back** from GPU in 4 MiB chunks to
check the entire materialization. This is validation traffic, not an
inference path. Same-size sparse file with incorrect payload: exit 3,
no result and rejection before CUDA initialization. Positive runs: host
peaks 143,945,728 / 143,183,872 B, both sampled board peaks 640 MiB,
zero high/max/OOM. Never compare those peaks as savings against the
full model: this consumer omits the other layers, the KV cache and the
activation multiply. No speed or language-quality result.

This is the packed Q4_K **common-bank control**, not a validation of the
four residual prefixes. Complete replay: from the sealed execution leaf
run `audit_sealed_first.py` and compare its stdout to `report.json`
(SHA-256 `c91ecaae02618323d3434754211ccf8c74fe373ebe457d455887be8369db3468`).
The earlier Windows idle probe failed before any model execution. The
same Windows command failed from the long WSL cwd but succeeded from
`/tmp`; the final launcher changes only that probe's cwd and verifies
UUID and zero utilization/memory on both sides. No readiness waiver.

**Next:** feed the real GPU-resident input of this projection to a native
multiply, leave the result on GPU for the next operation and compare
against the original quantized computation for both prefill and decode.
Count all transfers, separating oracle readback, before interpreting
resource or timing differences. Then exercise a genuinely progressive
base/residual branch; do not generalize success on the Q4_K control.
No new cross-model promotion on this micro-test.

Raw leaves are under `first-loan.s12imq/elastic-host.6Bw2ZE`. From
there, `sha256sum -c mistral-first-charge.sha256` checks the [receipt
list](evidence/mistral-first-charge.sha256). Results stay in their own
leaves: `first-charge-v2.CWEamk`, `lib-import.TtdHR8`, and
`sealed-native.ohxR97/native-short-probe.lkXCMr`. For the other two
studies, run `audit_first_charge.py` or `audit_library_import.py` from
their respective leaf and byte-compare stdout to the original report.
