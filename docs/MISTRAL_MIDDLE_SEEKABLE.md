# Stronger baseline: a fixed two-endpoint reader, not a whole-record straw man

Registered before inspecting this hybrid bank's lengths. This is a
different comparator from the two pre-registered physical arms. Compile
the frozen 217-group table at packaging time. For groups high in both
budget regimes use one flat native high record. For groups that switch,
store one standalone low extent and its one refinement: odd = parent then
middle; even = parent+middle concatenated into one low extent then terminal.
Physically acquire the entire low extent in one request; it contains real
individually hashed frames, and its upgrade still authenticates the actual
last parent. No duplicated high and low endpoint or cross-group sharing.
Store one 64-byte entry per extent plus the same 4-KiB-padded header/index.
This reader knows only the two compiled endpoints, not arbitrary precision
or token-dependent scores. It is a genuine limited progressive baseline,
not a conventional monolithic static quantizer.

First charge its entire packed disk footprint, all extra index pages each
forward, and the same nine-call schedule. During calls 3–6 it can keep
**whole native high groups only** in the 210 MiB cache. Give it both the
previous flat whole-group cohort and an exact optimum for its own measured
high wire sizes and original native GPU costs. No preloading; three warm
hits. Allow every non-high group its cheaper endpoint only when it is
actually low. Do not credit the HARP terminal cache to this baseline.
If the fixed layout fits the 1,780,891,648 B logical ceiling, physically
materialize it and replay rather than asserting a computed rate is a
measurement. If the 5% whole-request gain disappears against this
stronger control, say so without changing the primary result. This does
not by itself prove a quality or latency win for any implementation.
