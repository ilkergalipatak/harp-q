# MC1: prospective two-prompt replication and transfer floor

Freeze before scoring: use zero-based row **256** (the midpoint) of each
existing 512-row WikiText and Shakespeare panel. Expose its first 16 IDs
only. Require both prompts to differ from each other and both MC1 row-zero
prompts. If not, stop; do not redraw. No new corpus, download, scale, budget,
or routing rule. These are new MC1 *generation* cases, not unseen quality
data. Keep the [failed row-zero primary](MISTRAL_DOWN_CELLS.md) unchanged.

Run the same six isolated GPU-0 scopes: two independent dense full-history
controls, then four physical 2/4-GiB no-swap workers. Four greedy emissions
or EOS. In each control, save both the final-history and the first-issued
logits/ordered pages in that same process. For **each reference separately**,
require identical emitted tokens and stop, max absolute logit error ≤0.003,
max row-relative L2 ≤0.0001, zero greedy, selected-set and ordered-rank
disagreements; never compare past a divergent input. Require bit-exact
physical outputs between caps, the original per-forward down depths,
per-position queue and byte receipts. Report both judgments; overall pass
only when both pass for both prompts and caps. No timing admission from
this pilot alone.

Transfer accounting independent of ranks: each ordinary decode step uses
the cold packed projection payload once per distinct tensor, plus the
actually selected up-pages and one embedding row. With an unchanged GPU
weight-slot budget, even ideal arbitrary packet placement cannot save more
H2D bytes than that budget per step (same bytes/codec, no recomputation,
no retained weights outside slots). Compare actual H2D to this optimistic
floor; identify the greatest possible placement-only saving. Do not
interpret it as a bound for new encodings, new bits, batches, alternate
compute placement, or physically different budgets.
