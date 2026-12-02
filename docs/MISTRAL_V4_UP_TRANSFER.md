# Transfer real up leaves between depths with no change in total purchases

Register after the BF16 depth diagnostic and before the A scores. Same V4
bank and router as before, no new weight/format/text. **late** buys 12
up-W4 leaves/layer in 0–15, 28 in 16–31; **early** reverses the pattern;
**base** buys 20 throughout. Down remains 60 W4 including 12 W6 everywhere;
rerank it on the actually refined up output. Total always 640 up, 1,920 first
down and 384 second down frames per position. The reverse is a directional
control, not another selectable candidate. Use original 1,791 hot slots,
cold at the first token of each history; admit only after a real logical
request. Replay the ordered selections of every layer/position/arm, independently
of the scorer. Count all resulting guest cache misses. No measurements of NAND,
timing or physical H2D from a layer-major quality oracle. Distinguish peak
per-layer demand from total bytes. A C replication requires late vs base
≥1% pooled PPL gain, both halves lower, paired upper NLL <0, and mean modeled
suffix optional reads ≤101% of base. Report Q4 +1% upper margin independently.
No C if these fail, no tuning purchase widths on A; E stays closed.

## Result: keep the uniform up quota

WSL2 RTX 4090 GPU 0, Mistral-7B-v0.1, 4 GiB zero-swap quality worker;
64 A histories, 3,072 suffix targets. Existing paid V4 frames only; no
original BF16 access while scoring. In each arm, 422,051,840 logical
optional B/token. Frozen slots empty on the first token of each history.

| Up purchase (early/late) | PPL ↓ | Modeled optional guest reads/suffix token |
|---|---:|---:|
| Uniform (20/20) | **12.02804** | **209.873 MB** |
| Early-heavy (28/12), control | 12.05660 | 209.932 MB |
| Late-heavy (12/28), candidate | 12.07414 | 213.394 MB |
| Matched Q4_K_M | 11.68322 | not comparable |

Candidate vs base: PPL +0.383% (halves +0.406% / +0.360%, paired upper
+0.807%); vs Q4 +3.346% (upper +4.879%). Modeled optional reads +1.68%;
per-layer peak logical bytes rose from 13,189,120 to 14,336,000. Early-heavy
also worsened both halves and was never an alternative selection. Original
logits and all 32×64×64 baseline paid prefixes reproduced. Both promotion
gates failed. Do not rerun on C, measure latency for these candidates, or
equate all-unpaid BF16 headroom with the marginal value of the next W4 leaf.

Run `upshift-screen` with the usual isolated WSL wrapper. Replay both language
and cache with `scripts/audit_up_transfer.py D PANEL_A Q4_A REUSE screen`.
Mac reproduced cache bytes and decisions exactly; two exponentiated values
differed in the last bit. [Ledger](evidence/mistral-v4-up-transfer.sha256);
private archive `59f935ba5240941cffe9adf1312dc23c7de0a6b62e415901777b46848b654fc3`.
