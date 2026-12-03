# Early middle-stage authentication in streamed Mistral

Protocol fixed before the first GPU run. Use the unchanged one-group
read pipeline, full hybrid Mistral, WSL physical 4090 GPU 0, same 29
host cache entries, 1,472/1,536 MiB cgroup, no swap and 2,560 MiB board
and allocator gate. No weights, precision changes or quality reserve.
Control B is the previous ahead path; S and E both pay for the same new
proof worker with two-thread native verification. S submits the middle
check at demand, E after verified base ownership, before its consumer.
Neither may publish the middle before join. Trace release, demand,
native check, admission, copy and alternate-slot reuse. Charge all
worker memory to the same scope. Stale or corrupt results must fail.

First use separate guarded S/E witnesses on two rows (18 measured
forwards per arm) and the real direct-read failure fixture. Require exact
physical read identities, actual H2D totals per step, raw scores and KV,
all resource bounds and observed earlier execution before opening clocks.
Measure independent processes in order B/S/E, E/S/B, S/E/B, B/E/S;
rows 40–47, warm row 4, batch one, 16 prefill plus eight decode tokens.
Each comparison must beat its matched control by >5% on median sum of
nine forwards, win ≥6/8 requests and not increase pooled decode p95.
Only if **both** pass, open fresh interleaved native Q4_K_M controls and
fresh E repeats. Otherwise keep B and record the negative result. No
promotion to an independent model or a second language-quality sample.
