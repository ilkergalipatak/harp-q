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
