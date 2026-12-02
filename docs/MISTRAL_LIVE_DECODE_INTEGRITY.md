# Mistral optional weights while a request is live

Protocol, fixed before scoring. WSL2 RTX 4090 GPU 0, 2 GiB host with no
swap, existing 1,728 MiB CUDA allocator, one 16-ID development prompt
(rank-budget row 0), no external assets or reserve. All 32 layers,
live GPU KV, four width-one self-fed steps. Same byte-pinned model,
rank kernel, table, up queue and direct-read down ring as the earlier
healthy run. No speed or language-quality threshold.

Use the original private installed bank at prefill, step 16 and step
19. Only at steps 17 and 18 select from a second read-only directory,
with the same authenticated catalog. Three independent processes:
healthy; layer 31 optional file really absent; layer 0 selected body
really damaged. Do not change anyone's files or simulate an error code.
For healthy require bitwise agreement on logits, both natural rankings,
greedy history and packet bills with the earlier recorded history. For
missing, require zero reads/uploads for the absent file only on the two
affected steps, an independently reconstructed FP64 lower-prefix GEMV
on the live input at each step, then successful authenticated reads for
the restored layer and KV length 20. Corrupt must emit only the valid
prefill and step-16 results, then fail integrity at step 17 rather than
degrade, publish a token, or finalize a successful request. A client
records flushed token IDs, KV lengths and full score-vector digests.

Conditional recovery prediction, before reading results: layer 31's
down projection is after the final KV write. If both paths feed the
same token IDs through the restoration step, then restoring that file
should reproduce every healthy score bit at step 19. If the histories
diverge, report that and do not claim full-score recovery from a different
input. Earlier-layer gaps need not satisfy this prediction.

## Last-layer result

RTX 4090, driver 610.88, WSL2/ext4, Mistral-7B-v0.1. Healthy matched
the archived 640,000 FP32 logits, both sets of ranks and all selected
read/transfer bills. All five emissions (prompt and four decode steps)
were 403, 2358, 298, 625, 916 in both healthy and missing runs. The
absent layer issued zero upper reads/copies; each affected step saved
7,352,320 file bytes and 7,344,128 H2D bytes. Maximum local errors vs
two independent 4,096-output FP64 multiplies were 4.53e−7 and 3.69e−7.
The gap **did** change the logits (maximum 0.17599 / 0.17566);
restoring the layer reproduced all 32,000 step-19 scores exactly with
uninterrupted GPU KV. The corrupt client received only 403 and 2358:
selected-band integrity failed at step 17, with no successful result
or third token. No language benchmark or production fault-rate inference.
Mac replay matched WSL byte for byte. [Seals](evidence/mistral-decode-window.sha256).

Replay: `audit_decode_window.py ROOT OLD_R0_2E_FREE HEALTHY_SHA
MISSING_SHA CORRUPT_SHA GOLD_SHA`; WSL study `live-decode-window-v1`.

## Early-layer follow-up (registered before these runs)

Remove only **layer 0** over the identical two steps; restore at 19.
Same initial bank, prompt, layers, bytes per selected body and greedy
policy. Compare to the same intact earlier history and check two new
FP64 local vectors. Report raw-logit changes, not just token IDs.
If restored weights still yield different scores **on the same input
history**, test a diagnostic repair: retain the first 17 GPU KV entries,
discard just the two affected suffix positions and recompute them under
healthy weights on the IDs actually consumed. No new emitted tokens
during replay. Require original gap receipts/score bits, both replay
forwards matching the intact controls, and restored full scores at 19;
charge the additional complete forwards, including file and H2D. If
input IDs differ, do not conflate an actual greedy branch with KV drift.

On row 0 the two early local errors were <8.12e−9 vs FP64. The greedy
IDs stayed identical but simply restoring the file left all 32,000
scores different (max 0.029309, RMS 0.005688). Dropping the two
affected GPU KV positions, then replaying just those inputs on the healthy
bank, restored every score bit on both hidden forwards and on the next
emitted token. No intermediate prediction was sent to the client.
This demonstrated a repair, **not a cheap policy**: it cost two full
forwards, each 3,737,067,520 guest-file bytes and 4,047,249,408 H2D
bytes, versus 14,704,640 file bytes not read during the two gaps.
Active KV was not serialized, copied to SSD or silently reset to zero.

Replication fixed before scoring row 32: use this other previously
registered development prompt, unchanged 2 GiB envelope and same gap
positions, layers and checks. Use its own sealed healthy donor; no
tuning or additional prompt selection. Launch repair only if early
restoration is still different on identical input IDs. A changed history
requires a separate matched-input control; no exact-recovery claim then.

**Replication result.** Ten requests in total (five conditions for each
of two reused development prompts). The second prompt emitted
288, 442, 261, 4800, 6290. Its healthy 640,000 scores matched its own
donor. Layer 31's two gaps changed the current logits (max 0.18714 /
0.36628), without changing greedy IDs, and all 32,000 recovered scores
matched. Layer 0's gaps also left the IDs unchanged, but all 32,000
restored-step scores differed without repair (max 0.022586, RMS
0.005400). The two-step GPU repair matched every replay and restored
score bit, with the **same 7,474,135,040 file and 8,094,498,816 H2D
extra bytes** as row 0. Both corrupt requests rejected the first damaged
decode step after exactly two valid client emissions. Maximum local
FP64-reference error across all missing-layer vectors was <7.25e−7.

This establishes a state-dependency distinction for these two prompts
and fixed gap locations, not superiority in perplexity, latency or
arbitrary packet faults. Prefer investigating which packets to protect
before a KV write; full replay is a diagnostic reference, not a new
serving default. During the replication an offline reporter shadowed
the panel number with a token offset, leaving the repair decision
absent. Corrected the reporter and replayed its same checked raw data
before starting repair; no model run or threshold was replaced.

Replay row 32 using its `r32-2E/free-learned` donor and `--row 32`;
for either early-layer report supply its early/repair client SHAs and
gold SHA with `--early`. No model needed on the replay host.
