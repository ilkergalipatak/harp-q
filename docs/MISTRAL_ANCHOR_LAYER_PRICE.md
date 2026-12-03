# Does the 30 MiB result transfer to another Mistral down projection?

Freeze before inspecting the other packed tensors. Use the pinned existing
Mistral common file and its native index. List all 32 down-projection
kinds and shapes. From the numerically sorted layer IDs with *exactly*
the same Q4_K dimensions as the layer-16 pilot, exclude layer 16 and
select first, lower median and last, without inspecting their contents.
Report excluded kinds; do not reinterpret a Q6_K projection as Q4_K.
The success criterion for breadth on this panel is three admitted
full endpoints at the same inclusive 30 MiB cold budget, otherwise
report every individual miss. No refitting or alternate coder.

For each selected tensor emit real separately aligned parent and child
files and a padded catalog under an exclusive fresh leaf. Use the
frozen parent zero-point bins, unchanged child coder, 64 dependency
pairs, 128-output strips and SHA-256 identity for *that* matrix.
Derive raw, coarse-wire and FP32 references from the original native
blocks before rebuilding. In separate verify invocations open only the
new catalog and parent (coarse), or new catalog and both packs (full);
match previous digests and pay all file bytes including the index.
No GPU launch is authorized by a size result alone; this panel does
not measure SSD traffic in a live forward, latency, PPL or other models.
