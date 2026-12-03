# Where do the new compressed reader's seconds go?

The first unblinded split request is slow; its complete paired clock is
not yet known. Profile before proposing a new decoder. This is a separate
instrumented **gate/up delivery** test, not a full-model throughput run.
Use GPU 0, the sealed split bank, 4 GiB host/no swap and 4 GiB PyTorch
capacity. No concurrent request timing or competing disk build. Stay at
the high hybrid endpoint with no cache hits. Select two groups in every
layer by a fixed SHA-256 ordering of group ID with domain `profile-v1:`
(64 total); choose no group by observed timing. Unscored warm-up of two
other groups, then one forward and one reverse measured traversal.

Separate wall time spent reading/copying aligned extents, authenticating
frames, host decoding, authenticating decoded bytes, uploading packed
bytes and expanding to FP32 on GPU. Synchronize uploads/expansion to
attribute their own time, so do not treat these samples as a production
overlap benchmark. Within host decoding count time inside the existing
native rANS **wrapper** separately (includes wrapper copies, not just
its C++ loop). Check every resulting FP32 group against the existing
reader by hash outside the clock, in both traversals. Only call a stage
dominant if it accounts for >50% of measured group-delivery time in
both parity strata, in both traversal orders. Report the other stages
even on a miss. No faster-code or full decode claim on this profile.
