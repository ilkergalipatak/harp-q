# Marian-specific W4 reconstruction of missing decoder bands

This is a new candidate after the failed Mistral table transfer. Six
decoder fc2 layers, eight magnitude codes per layer. Keep original
signed scale groups of 128, ordinary stored weights and ordinary W6
on whichever band is actually selected. Fit one FP16 value per layer
and W4 code by minimizing scale-weighted squared error in its original
W4 cell. Fit only even-numbered transposed input rows, hold out odd rows.
The four complete scale groups in a row always go to the same split;
each of eight possible input bands has the same fit/test count. No
tokens, translation labels or language rankings in the fit. Six
tables total 96 bytes, one 4 KiB aligned auxiliary artifact. Keep the
same half-fit table after scoring; no refit or picking favorable layers.

Before running: require all 48 possible layer/selected-band cases to
improve held-out weight SSE, pooled reduction ≥5%. Independently
reconstruct the table from fit-only sufficient statistics and check
against direct held-out errors. This is a post-zero-fit development
test, not new independent model data.

Only on this pass, use the original (previously reported) WMT24++ EN-DE
256-segment, 170-document *development* panel, not the segment-disjoint
replication or new data. Four frozen dense GPU teacher-forced controls:
ordinary dynamic, corrected dynamic, ordinary fixed and corrected fixed.
Keep all six original fixed band IDs, or rank by the original activation
energy for dynamic. Require ordinary to reproduce the two archived
controls. Primary: corrected dynamic vs ordinary dynamic, upper one-sided
paired document-bootstrap NLL difference <0. Also require corrected
dynamic vs corrected fixed to pass the same bound, not only a comparison
to a weaker uncorrected baseline. All target tokens incl. EOS, same
registered 5,000 draws/seed as the previous WMT teacher study. Report
corrected fixed vs ordinary fixed descriptively. A pass qualifies a
separate real-streamed/greedy generation test; a fail is retained.
Teacher scores never establish chrF, free translation quality or speed.
