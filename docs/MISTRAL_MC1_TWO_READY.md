# Mistral MC1: can two ready requests share one authenticated acquisition?

This is a physical **equivalence and traffic** experiment, not a clock.
The failed final-history rank checks in the [midpoint
replication](MISTRAL_MC1_REPLICATION.md) still stand. Use the two
previously sealed row-256 requests to compare each lane with its own
MC1 physical result. This is not an independent quality panel.

Use the unmodified quality-admitted MC1 down pack/kernel, original static
placement, grouped up pages, and original CUDA arithmetic in all arms.
No MB1, host-side decoding, new weight cache, or speculative page union.
Provide only the first 16 IDs, generate up to four greedy tokens or EOS
per request, and keep separate growing GPU KV. Compare serial (warm cache
retained between requests) and paired (one mandatory acquisition per
projection, both lanes compute, optional pages selected and paid separately).
Order: at 2 GiB serial then paired (Wiki, play); at 4 GiB paired then
serial (play, Wiki). WSL2 GPU 0, no swap, unchanged GPU allocator ceiling.

Require every 32,000-word score row, greedy emission and ordered
page list to be bit-exact to the isolated physical control. Reconcile
all 224 mandatory matrix acquisitions and the 32 actual MC1 computations
per active lane and forward with the registered W6/W8 depths. Audit
per-request optional reads, embedding bytes, guest read counters, identical
compressed slot budgets and private GPU KV. Advance the reuse hypothesis
only with both file and H2D bytes reduced at both caps, no skipped work,
and unchanged optional/embedding bills. No speed claim from this run.
