# Can exact paired Q4 fit the read cap with lossless packet transport?

Weights-only preflight registered after closing the 256-history stride
test, before scanning either bank. No new histories, language scores, or
new weights. On WSL scan the existing HQRPAIR1 base and child in their
actual on-disk byte order, independently for every 128-row pair. Try only
DEFLATE (zlib wrapper, level 6, no external dictionary) versus the raw
body. Verify each decompression and the two full original stream hashes.
Charge the smaller whole 4 KiB-aligned extent; use raw on ties. Roll up
both banks (3,584 parents and 3,584 children).

Use a favorable lower bill for **this codec and packet layout**: payload
plus the existing 372,736 B integrity index, 1,024 B centers and 587 B
manifest. Ignore new variable-offset descriptors and omit the mask for
the all-child case. If even this optimistic figure exceeds the historical
1,673,914,919 B cap, reject pure cold lossless transport for this layout.
Report the exact shortfall; it is not a bound on other codecs, warm
residency or attainable batch-1 latency. No serving change on a miss.

The scan round-tripped all **7,168** extents. With zlib 1.3.1 all 3,584
parents became smaller after alignment (1,115,684,864 B combined); **none**
of the children saved a page (939,524,096 B). Even before new offset
metadata the bill is **2,055,583,307 B**, **381,668,388 B over budget**.
Buying exact cold precision by this compression alone fails.

### Equal-cache static control, registered after the cold scan

Price the same two roles directly from the pinned original GGUF, joining
the native gate and up bytes for each of the same 3,584 stripes into one
independently decodable extent. Use exactly the same compressor, tie rule,
alignment and byte-level verification. Compare exact split vs exact static
payload with an ideal, pre-populated **equal** 256 / 512 MiB stored-page
cache. Every gate/up page is consumed per panel pass; both methods get
the same byte credit, with no fragmentation, refill or eviction charges
for either. Report cold payload separately. To justify building a new
cache-enabled transport on this evidence alone require at least 5% less
remaining payload than static at **both** caps. This is a sensitivity
calculation on measured encodings, not observed SSD traffic or a warm
serving benchmark. No more language panels are opened.

| Weight-page payload | Exact split (B) | Exact native layout (B) | Split saving |
|---|---:|---:|---:|
| Cold, no cache | 2,055,208,960 | 2,084,102,144 | 1.39% |
| Ideal 256 MiB warm | 1,786,773,504 | 1,815,666,688 | 1.59% |
| Ideal 512 MiB warm | 1,518,338,048 | 1,547,231,232 | 1.87% |

All 3,584 original-Q4 static extents compressed by at least one page and
round-tripped. Equal cache leaves only **28,893,184 bytes** difference in
either warm model, not hundreds of MiB. Neither budget meets 5%.
Do not implement a codec-enabled serving worker on this evidence. Warm
cache preload is not free and this table measures neither residency nor
SSD latency. This control uses original interleaved GGUF **weight layout**
repacked per pair; it is not a timed llama.cpp run.

Reproduce on the private study host with
`PYTHONPATH=src python scripts/price_recoverable_transport.py BANK ORIGINAL_Q4_GGUF`.
The [ledger](evidence/mistral-recoverable-pairs.sha256) pins both summaries.
