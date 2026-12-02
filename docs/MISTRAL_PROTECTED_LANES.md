# Prospective quality test: spend the same residual budget across all stripes

Changing physical order cannot improve HARP-1904's language quality.
Different hypothesis: give **every** gate/up weight a 3-bit reconstruction
and spend the remaining 28 MiB on the exact low bit of two input channels
per native 32-channel subgroup. For each layer choose the two largest
channel sums of squared activation on the first 1,024 sealed teacher
positions, smaller index at ties; both roles see the same inputs. Sort
the selected pair by channel before packing. No use of held activations
or language losses for selection.

Mandatory parent is the original executable HQRPAIR1 (two high digits
and native affine metadata). At the first optional precision a native
digit q reconstructs as 2*(q>>1)+0.5 on ordinary lanes and q on the two
protected lanes. This is explicitly **mixed effective 3/4-bit**, not
four bits of independent information everywhere. A private second-stage
coding can encode the upper residual bit for every weight and the lower
bit for the protected ones. Both are part of one authenticated optional
packet, not independently schedulable partial stages. A later dependent
packet could carry the remaining low bits to recover exact Q4; do not
claim a working endpoint until physically emitted and independently tested.
No change to the released format.

Per stripe pair the first child would use 139,264 B, across all stripes
499,122,176 B: exactly the HARP-1904 selected child payload. A terminal
packet would use a further 122,880 B per pair, not read at intermediate
precision. Charge the layer selectors (32×128×2 five-bit lane IDs =
5,120 B) and authenticator/index/catalog bytes. A fixed mixed-precision
implementation with the same lane map would reconstruct the **same**
weights; any adaptive advantage must be demonstrated separately.

First run an untimed GPU-0 mechanism screen on the other 1,024 teacher
positions. Compare actual linear projection SSE to native Q4 in all
32 layers and both roles: static three-bit; identical-rate fixed lanes
0 and 16; proposed fit-only lanes. Use the signed missing low-bit error
times the real affine step; independently check direct native Q4 and
reconstructed weights on one full stripe of each layer/role. Require
≥10% pooled reduction vs static and ≥5% vs fixed in **each** role and
lower SSE vs both in ≥24/32 layers. No comparison against BF16 claimed.
Only a pass justifies a full physical bank and language experiment on
existing calibration A; neither this screen nor A replaces disjoint
language confirmation or a systems comparison.

The held projection screen passed: SSE reductions vs static were
26.214% (gate) and 25.247% (up); vs fixed lanes, 20.622% and 19.749%.
Both comparisons improved in every layer for each role. The selected
two of 32 channels carried 21.929% mean fit activation energy across
layers. All 192 independent direct-projection checks passed (maximum
relative norm discrepancy 4.22e-6).

Before language scoring: build complete middle and terminal packets,
verify every native residual digit on reopen and price metadata. Score
only calibration A: same 64 histories, 47 observed suffix targets,
original 227 common tensors; actual middle-packet reads, no terminal
payload read. Compare with a fixed lanes 0/16 arm at the same rate, the
static three-bit incumbent and external Q4. Require both halves and
one-sided whole-history bootstrap upper ≤+1% vs Q4, and strictly below
0% vs fixed lanes and static three-bit (10,000 draws, seed 620735).
A pass is a calibration pass only; a miss is not a confirmation. Do not
open either of the previously spent 256-history panels.

## Complete private banks and full-model result

Both arms were physically built. Per arm: unchanged 1,174,405,120 B
parent, 499,122,176 B middle, 440,401,920 B terminal, 372,736 B middle
index, 243,712 B terminal index, and an actual 8,192 B catalog containing
the selector, centers and stream/index identities. **1,673,908,224 B**
for a middle pass including its metadata (6,695 B slack); complete
logical bank 2,114,553,856 B. These are gate/up bytes, not the size of
the entire model. All 3,758,096,384 native scalar digits per arm were
recovered from the ordered packet chain on independent reopen. Both
ancestors and every CRC32C/SHA-256 matched. No end-to-end GPU terminal
or parent-only generation test in this variant yet.

WSL2/ext4, physical RTX 4090 GPU 0, driver 610.88, PyTorch 2.7.1+cu126,
FP32, deterministic math/TF32 off, 4 GiB/no-swap guest scopes. Untimed
full-model graph on A, 64 histories × 64 positions, 47 observed suffix
targets each, no KV. Both runs read only parent+middle for gate/up with
terminal pack/index and original residual file masked out. All 64 expanded
gate/up matrices per arm matched the independent CPU calculation by hash,
and all 227 other tensor entries matched the three-bit control.

| Calibration A (lower PPL is better) | PPL |
|---|---:|
| Native external Q4_K_M | 11.80235 |
| Protected lanes selected on teacher activations | **11.86265** |
| Fixed SQ3A0001 gate/up | 11.94913 |
| Same middle rate, fixed lanes 0/16 | 11.96172 |
| Prior 1,904-child HARP | 12.16844 |

| Learned minus comparator: relative PPL | Point | One-sided 95% upper | Two history halves |
|---|---:|---:|---:|
| Native external Q4 | +0.511% | **+1.084%** | +0.366%, +0.657% |
| Same-rate fixed lanes | −0.828% | −0.422% | −0.640%, −1.016% |
| Static three-bit | −0.724% | −0.320% | −0.653%, −0.794% |
| Prior HARP-1904 | −2.513% | −1.105% | −3.258%, −1.762% |

**The compound gate failed.** The learned placement beat both required
controls on calibration, but its Q4 upper exceeded +1% by 0.084
percentage points. No reroll, held-out language claim, throughput claim,
or family promotion. The fixed-rate comparison to static three-bit is
not a byte-for-byte match: HQLAN uses 28 MiB more gate/up payload per
pass than static. The fixed-lane arm is the exact price control.

Next hypothesis, not a result: the restriction of exactly two lanes per
32-channel group can waste a purchase in quiet groups. Keep exactly 256
protected channels per layer and use activation energy times native
step-squared to rank across groups. Fund an exact bitmap/combinatorial
selector and compare against the frozen two-per-group incumbent, not just
the weaker fixed lanes. Require a held proxy improvement before language
scoring. Do not loosen the +1% gate.

Reproduction on WSL: set the prior clock's `G,L,C,B,S,I` plus `A`
(sealed activation directory). In the same private study cwd, in 4 GiB
no-swap scopes, run `scripts/run_protected_lanes.py fit`, then `screen`,
then `pack learned`, `pack fixed`, and `verify ARM` on both directories.
Run `score ABSOLUTE_ARM_DIR` from each new quality directory with its
terminal files and original res.pack bound to /dev/null; use the same
GPU UUID and deterministic CUBLAS environment as the clock. Source data
and per-history scores remain in WSL under `parent-hist.Bh0Iql/lane-screen.LByGKP`.
From that study root, set `S` to the prior static three-bit bank and
`R` to the budget ladder's 1,904-child score directory, then run
`python /path/to/repo/scripts/audit_protected_lanes.py` to recompute
the paired confidence bounds and pass/fail decision without a new GPU run.
[Evidence identities](evidence/mistral-protected-lanes.sha256).
