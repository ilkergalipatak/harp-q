# Same bytes, original up weights, MC1 down refinements only

Preregister before building the alternative. Unlike the [up experiment](MISTRAL_RESIDUAL_CELLS.md),
every position uses the down refinement. Apply the *same* MC1 cell rule
without fitting to exactly 32 down matrices [4096,14336]. Preserve the
original up, gate, attention, shared weights, row order and selected up
budget. Preserve W6 down in 28 layers and W8 in zero-based layers
1, 24, 29, 30. No new model, corpus, bit, scale or substituted layer.
Keep the serving code and both original packs untouched.

Authenticate both BF16 shards, original manifest and all original down
frames. Require identical W2/W4 bodies and all four aligned sizes per
matrix, completely valid candidate ancestry, finite executable prefixes,
and first-stripe NumPy/GPU equality for all four depths on every matrix.
Record actual requested down depth per layer; don't infer it from a name.
Run separate network-isolated 4-GiB/no-swap processes on WSL GPU 0.
On the 64 existing WikiText-train development windows (4,096 targets),
fresh original and candidate fixed/dynamic forwards must reproduce original
control losses and page receipts, exact fixed plans and both aligned bills.
Apply the unchanged up-study decision: both mean NLLs must improve and
dynamic relative PPL change must be ≤−0.2% with one-sided 95% paired
bootstrap upper NLL <0 (10,000 window draws, seed 620472). A failure stops
this candidate without opening external data. No combing the 32 layers.

**Conditional external test.** Only after passing the above, take the
entire two previously sealed 512-window WikiText and Shakespeare panels,
eight original chunks per source, in original order. These are held out
from fitting, not previously unexamined texts. No sequential outcome
peek, rerouting, tuning or subset replacement. Run the unchanged natural
dynamic candidate for each chunk; confirm both old natural controls
against their original receipts on chunk zero per source. Bind all
512×64 input/target histories per source, original micro and real full
33-layer llama.cpp Q4_K_M scores. Check the archived raw Q4 scores on WSL.
Score source-wise old-vs-new and Q4-vs-new. With the 32 contiguous
16-window strata resampled together (10,000 draws, PCG64 620474),
advance only if on **both sources** the upper mean change vs original
dynamic is <0 and vs external Q4 is ≤ln(1.01). Report window and stratum
counts, mean PPL ratios and limits. No pooling; no serving or timing
claim even if successful. A pass would warrant a separate physical
SSD→RAM→GPU qualification at both memory caps.

**Development result.** Both fresh original arms exactly reproduced all window
losses and all layer/page receipts. The fixed arm improved by 0.7051%
relative PPL (−0.0070764 nat/target, upper −0.0027743; 41/64 wins). The
dynamic arm improved by 0.3713% (−0.0037199, upper −0.0005911; 39/64
wins). Each of the four forwards accounted for 5,396,496,384 aligned
reference file bytes. The 4-GiB/no-swap WSL workers and independent Mac
audit agreed: the development gate passed.

Before reading external results, register one descriptive, no-GPU
diagnostic. Scan every original BF16 down weight and both complete
authenticated down packs; recompute MSE separately at W6/W8. Also
aggregate the original/new SSE at the **actual depth recorded for each
layer**, rather than averaging W6 and W8 percentages. Distortion cannot
override either language-quality gate.
