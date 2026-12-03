# Does the 30 MiB result transfer to another Mistral down projection?

Freeze before inspecting the other packed tensors. Use the pinned existing
Mistral common file and its native index. List all 32 down-projection
kinds and shapes. From the numerically sorted layer IDs with *exactly*
the same Q4_K dimensions as the layer-16 pilot, exclude layer 16 and
select first, lower median and last, without inspecting their contents.
Report excluded kinds; do not reinterpret a Q6_K projection as Q4_K.
The success criterion for breadth on this panel is three admitted
full endpoints at the same inclusive 30 MiB cold budget, otherwise
report every individual miss. No refitting or alternate coder.

For each selected tensor emit real separately aligned parent and child
files and a padded catalog under an exclusive fresh leaf. Use the
frozen parent zero-point bins, unchanged child coder, 64 dependency
pairs, 128-output strips and SHA-256 identity for *that* matrix.
Derive raw, coarse-wire and FP32 references from the original native
blocks before rebuilding. In separate verify invocations open only the
new catalog and parent (coarse), or new catalog and both packs (full);
match previous digests and pay all file bytes including the index.
No GPU launch is authorized by a size result alone; this panel does
not measure SSD traffic in a live forward, latency, PPL or other models.

## Result on the existing WSL model

The pinned 32-layer Mistral common index contained 16 Q4_K and 16 Q6_K
down projections. Excluding the existing layer 16 left 15 eligible
Q4_K matrices. The frozen rule chose **4, 14, 26**. All three passed
the 30 MiB full-endpoint file-size gate and both independent reopen
checks. All coarse, packed and FP32 identities are recorded privately.
The original native pack was checked against its entire registered SHA-256
before extracting the three ranges. No model or text was downloaded.

| Layer | Parent body bytes | Child body bytes | Aligned total incl. catalog | Margin |
|---:|---:|---:|---:|---:|
| 4 | 16,575,023 | 14,510,690 | 31,338,496 | 118,784 |
| 14 | 16,524,990 | 14,505,147 | 31,338,496 | 118,784 |
| 26 | 16,593,372 | 14,514,114 | 31,338,496 | 118,784 |

Different weight and FP32 digests, and different logical lengths; the
same physical bill results from rounding the individual frames to 4 KiB.
Per matrix it includes 16,646,144 B of parents, 14,680,064 B of children
and a 12,288 B catalog. These three are *file-price replications*, not
three additional GPU inference runs. The original layer-16 GPU result
is [reported separately](MISTRAL_ANCHOR_PARENT_PRICE.md). The generalized
reader also reproduced both prior layer-16 file receipts unmodified.

WSL leaf `anchor-layers.D1HHi6`; [checked artifact list](evidence/mistral-anchor-layers.sha256).
In its original Python environment, set `BUILD_PIN` to the verified
digest of `build.json`; both `"$py" price_anchor_layers.py coarse` and
`"$py" price_anchor_layers.py full` reproduce the corresponding JSON.
Next: test multiple eligible layers **in the same live graph**, with
each target's own source identity, grouped actual guest reads, host
scratch and board accounting, and per-step score/KV controls. Keep
Q6_K, latency promotion and cross-model confirmation separate.
