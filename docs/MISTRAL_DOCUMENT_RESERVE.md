# Outcome-blind Mistral domain-transfer roster

The previous WikiText test file is exhausted at article level. Before
computing any Mistral score on WMT, freeze two disjoint collections from
the **already local** WMT24++ en→de file. A count-only inventory (no
model) found 266 distinct eligible 65-ID prefixes in 131 documents. WMT
has been used for Marian translation, so this is **not** a never-used
project dataset or a test of pretraining contamination.

Use only the English source, document/segment IDs, domain and publisher's
bad-source flag. No translations, model outputs or Marian results. With
the pinned Mistral tokenizer, no BOS/EOS, use positions 0..64 of a single
natural segment. Never concatenate sentences. Sort documents, then their
eligible segments, by SHA-256 with fixed salts. Admit at most one row per
document; skip segments sharing any contiguous 12 IDs with previously
admitted rows or with the 64 Mistral development and two 512-row external
Mistral panels. These guards cover these **three panels**, not all text
the model may have seen. Do not redraw or change salts on shortfall.

First 64 documents form a domain-transfer screen; every remaining eligible
document goes into a separate reserve (require ≥48). Keep texts, token
arrays and document identifiers off Git. No quality score is part of
freezing. A deployment result needs actual streamed histories; dense
or layer-major scores alone cannot establish speed or actual SSD traffic.
Do not open the reserve for model selection. At this stage no reserve
test has been run or approved as a substitute for a final publication set.
