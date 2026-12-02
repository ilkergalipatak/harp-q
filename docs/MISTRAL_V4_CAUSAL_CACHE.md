# Can an adaptive RAM dictionary cut multiple packet-service costs?

Registered after the [4 GiB profile](MISTRAL_V4_SERVICE_PROFILE.md), before
computing cache-policy outcomes. No new corpus, GPU slots, RAM frame slots,
model weights or routing decisions. Count the same 1,791 RAM slots and
143,360-byte frames. At 4 GiB there are no warm parent reads; add the
unchanged 8,192-byte embedding row when reporting guest bytes.

1. Compute a hindsight ceiling for each archived development C window.
   Start at position 16 with at most 1,791 frames actually seen earlier
   in that window. Misses cannot be used before their first real demand.
   At every *role* boundary let a perfect controller keep the items with
   earliest future next demand from current cache plus this role's batch.
   This optimistic controller gets future ranks, free metadata and atomic
   replacement after staging. It is not an implementable router. Verify
   the ceiling against exhaustive dynamic programming on small cases.
2. If the ceiling offers at least 10% lower guest bytes on both 32-window
   C halves, try **one** causal rule, not a search: reserve the highest
   expected-frequency keys using global A counts as eight pseudo-tokens
   plus only completed tokens from the current window. Lower key breaks
   ties. Recompute the desired set between tokens, discard unselected
   entries, admit missing desired frames only on a later real request.
   Compare with the original A-frequency cache, reset both at each window.
   Baseline scores and paid ranks need not be regenerated; authenticate
   their archived receipts and reproduce physical bytes on live rows 16,48.
3. Require at least 5% fewer guest bytes on **both halves of A** before
   evaluating the rule on C; A supplied the global prior and is not fresh
   evidence. On C require ≥5% on both halves and a strictly negative
   one-sided paired whole-window bootstrap upper byte delta (10,000 draws).
   Log eviction counts; no read-ahead. Do not infer clocks, real NAND bytes,
   unchanged production RAM usage, or a speed win from this replay.

## Result: there is headroom, but the online rule captures little

Same 64 × 48 measured positions per panel. On C the fixed dictionary
requires **209.515 MB/token** (decimal, including the embedding row).
The optimistic role-boundary schedule needs **167.307 MB/token**:
20.49% / 19.80% lower on the two halves; all 64 windows improve. This
is a ceiling on savings in this fixed graph/pool, not a serving result.
Exchange argument: after a role, replacing a kept later-use frame with
an eligible sooner-use one cannot reduce total future hits. Both are
unrequested until the earlier's next use. If missing the later frame costs
a subsequent hit, the earlier hit compensates; both schedules may keep the
later frame at that request. A tied next role has equal value. The role may
keep or bypass each requested frame.
The future-aware warm start is chosen only from previously seen frames.
The tiny exhaustive test enumerates allowed cache transitions, including
bypass, across variable batches. Real admission constraints can be stricter.

On A the past-only rule requires **209.407 vs 209.881 MB/token** fixed
(−0.226%; half savings 0.246% / 0.206%; 33/64 window wins). It evicts
16.15 frames per measured token on average. Paired one-sided upper delta
−0.048 MB/token; a detectable but tiny change is not the required 5%.
**No adaptive C run, live port or clock credit.** Fixed simulated reads
match all 96 existing live warm-position guest counters on rows 16/48.
WSL and Mac independently generated identical JSON; see the
[ledger](evidence/mistral-v4-service-profile.sha256). Reproduce with
`audit_v4_dictionary.py REUSE_DIR SPLIT_DIR HISTORICAL_DIR NEW_JSON`.
