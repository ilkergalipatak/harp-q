# Granite S1: authenticated W8 stripes on a resident W6 expert

Development mechanism fixture, frozen before opening layer 0, expert 0. Not a transfer
of the failed dense policy, a selection algorithm, an external quality panel, or a clock.
Only the existing HQRG3201 input/output files for this expert, bound to the published
Granite RTN manifest. No download. No new container. Build an offline receipt of the
complete-frame SHA-256 values for two matrices × eight stripes × four depths from
whole-stage files authenticated against the old manifest. Pin the resulting 2,048-byte
index before use. Count its bytes separately from W6 acquisition and optional reads.

In each projection keep W6 for all eight 128-row stripes; request W8 on stripes
0, 2, 5 and 7. Open with O_DIRECT; count and verify the exact offsets and successful
read lengths. No combining through unwanted ranges. A missing complete optional
frame at aligned EOF falls back for that stripe; a partial frame or wrong digest
is an error. Never modify the original bank. Test the real masks and an input-only
optional EOF at seven frames on disposable copies; corrupt a selected frame on a copy.
Check the mixed-matrix expert output on GPU 0 against independently decoded full
W6/W8 rows selected offline, with fixed synthetic activations (not model quality).
No publishing timings or total VRAM claims from this one expert.
