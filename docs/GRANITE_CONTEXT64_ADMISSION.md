# May the 32-position Granite arithmetic be reused at 64 positions?

No longer-context timing or new language test until arithmetic is admitted.
First test the unchanged compact QK and AV evaluation rules at lengths
33–64, plus length 32 as a positive sentinel. Only the independent test
driver grows its operand buffers. Actual decoder remains at 32 positions.
Use eight predeclared signed/cancellation and nonunit cases per length,
fresh PCG64 seed 620452, 16 query heads, 8 repeated KV heads, width 64.
PyTorch BF16 CUDA batched matmul produces the independent expected words.
The native worker sees operands, never expected outputs. Include actual
ballast for 32 additional KV positions (1,572,864 bytes) plus test buffers.
Run once at each previously admitted host/device cap on GPU 0 only, after
system clocks finish. No swap, read correct output size and require equal
raw native words across budgets. One wrong bit (including signed zero)
blocks longer-context full-model timing. Report differing scalar entries
and failing lengths separately for QK and AV, and whether length 32 passes.
Even a pass admits only these products: long softmax, RoPE, full-model
scores, selected experts, budgets and real token latency remain unverified.

## Result: keep the production experiment at 32 positions

One RTX 4090, WSL2, driver 610.88, SM89/G++12, PyTorch 2.7.1+cu126.
Both guarded native workers completed 264 cases, 528 products, 473,088
BF16 output words. At length 32 all words matched, including signed zero.
Both budget arms returned **identical bytes** but did not match the
independent CUDA reference beyond the sentinel:

| Operation | Differing / tested words (32–64) | Affected late widths |
|---|---:|---|
| QK (similarities) | 19,515 / 202,752 | 45–47, 49–55, 57–63 (17/32 late widths) |
| AV (weighted values) | 31,521 / 270,336 | every width 33–64 (32/32) |

This counts exact-bit disagreements on deliberate numerical stress cases;
it is not a language-error rate. Host peaks 104,300,544 / 104,128,512 B;
tracked device peaks 293,367,920 / 324,038,768 B include touched model
ballast and test buffers, not a running long decoder. Zero swap/OOM.
The operator gate **failed**. No full-model context-64 timing was run.

As a diagnostic, we profiled the reference on the *same* nonunit case 4
at each of the 33 widths. Each observed QK and AV output still matched
its sealed expected bits. AV at 32 uses an `internal::gemvx` specialization;
all 33–64 use `gemvNSP_kernel<...,1,32,4,1024,...>`. QK used one
specialization at multiples of eight and another elsewhere. The latter
name appears at both matching and differing widths: a name is not an
arithmetic schedule. Next isolate the reduction order on these shapes,
then check a separately seeded cancellation panel before any integrated
64-position experiment. Do not lower tolerances or extrapolate short clocks.

WSL `context32-v1/attention64-screen-v1`. Generate with
`scripts/granite_vendor_oracle.py GOLDEN --late64` inside the RTX-only
environment; the isolated run and host audit are `scripts/granite_late64.py
run ROOT STUDY` and `audit STUDY RECEIPTS_SHA`. On Mac, `--portable`
recompares raw golden and native outputs, binaries, scopes and logs,
without re-reading the synthetic input which the WSL auditor hashed.
It reproduced the report exactly. `scripts/inspect_granite_late_dispatch.py STUDY`
records kernel names, not speed. [Evidence](evidence/granite-attention64-screen.sha256).
Final WSL suite 1,220/1,220; Mac 1,220 Python cases with 30 platform
skips, 15 native tests executed and 20 explicit native skips.

Follow-up: the [frozen reduction repair](GRANITE_CONTEXT64_REPAIR.md) passed
the old panel, an independent panel and the short control. The failure above
is retained as the pre-repair result.
