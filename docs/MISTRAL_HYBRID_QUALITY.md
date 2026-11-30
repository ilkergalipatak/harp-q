# Does the Q4 quality comparison survive hybrid placement?

WSL2, single physical GPU 0. This placement sensitivity study changes
only the offload count of the pinned b6000 Q4_K_M quality executable:
14 of 33 layers instead of all 33. It does **not** time either system.
Use all 512 fixed 65-ID windows on each of the two previously scored
sources: original order, 64 targets per window, 32 windows per scorer,
batch-one independent histories. No downloads, new panels, HARP rerun,
tuning or substitution. Frozen HARP/window losses and original Q4
receipts remain unchanged. Separate fresh 4 GiB / no-swap scopes per
64-window chunk. No claim of 2,560 MiB whole-client GPU enforcement.

Before inspecting new scores: recompute per-window external NLL from all
32 raw FP32 pieces and require their stderr receipts to confirm 14/33.
Apply the original two blocking methods, seeds, and joint noninferiority
decision separately per source, replacing *only* the external window
vector. Report full vs hybrid Q4 PPL, HARP vs hybrid, both one-sided
95% upper bounds, and token argmax agreement between the two placements.
Do not use partial chunks or promotion by pooling the two sources.
This tests the placement used in decode, not the incremental execution
mode itself. Hardware clocks and native MPS admission remain separate.
