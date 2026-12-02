# Independent gate/up child reads at the same all-in budget

Separate development hypothesis, registered after the recoverable-pair study
and before evaluating any role-only language score. Reuse exactly the same
parent, child and centroid bytes. Split the previous optional 256 KiB pair
into two independently authenticated 128 KiB role packets. The parent still
contains both coarse roles. Each child digest commits to its parent digest,
the gate/up role byte and the child payload. No sibling read to authenticate.

Charge the 108-byte index records, manifest, centroid table and a full
896-byte policy mask. Drop one 128 KiB child if necessary to fit the old
1,673,914,919-byte gate/up all-in cap. No cache or page-cache credit.

For exactly 3,807 roles, preregister **up-first** as the only candidate.
Buy the up child in all 3,584 pairs; spend the remaining 223 gate children
uniformly (7 each in layers 0–30, 6 in layer 31; floor(j*112/count)).
This is motivated by earlier independent low-bit role screens, not fitted
to new suffix labels. Controls use the same bytes: reverse the roles;
alternate the primary role by (layer+stripe) parity and buy its missing
partner in those 223 positions; reproduce the previous closed-pair stride
but remove its last paid gate child in layer 31. The latter differs by only
one 128 KiB purchase from the reported HQRPAIR1 stride.

Verify an all-role read returns exactly the original raw and compact Q4
logit hashes through the **new** request protocol before interpreting any
partial arm. Require counted offsets and file lengths for every arm. Use
the identical 64-window development screen and native Q4 reference as
HQRPAIR1. The primary up-first must (i) beat equal-budget paired stride
and previous HQZERO01-full in both halves of the 32 odd windows and at
the one-sided 95% upper, and (ii) stay within +1% on all three comparisons
against native Q4, 10,000 whole-window draws, seed 620732. Gate-first and
checkerboard are diagnostics, not alternative winners. This panel has
already informed design choices; a pass requires a new independent panel
before any joint quality/memory/latency claim.

## Result

The new catalog is **387,072 B**; with its actual manifest, 1,024 B of
centers and one 896 B mask, metadata totals 389,619 B. With 3,807 child
reads of 131,072 B and the same mandatory layer bytes, the all-in bill
is **1,673,785,843 B**, leaving 129,076 B — not enough for another role.
Parent and child files are physically shared with HQRPAIR1. The new
catalog does not replicate the original weight payloads. Two separate
role-only offline verification passes each read 448 MiB; no sibling
was needed. The full role protocol reproduced the original Q4 complete
logit SHA-256. Each of the four constrained GPU jobs actually read its own
3,807 selected role offsets and **498,991,104** optional bytes.

| Odd development histories, same price | PPL ↓ | vs native Q4 | One-sided upper |
|---|---:|---:|---:|
| Up first (primary) | 14.19461 | +6.324% | +9.313% |
| Gate first | 13.90519 | +4.156% | +6.161% |
| Checkerboard | 14.00272 | +4.887% | +7.549% |
| Equispaced paired control, one fewer gate | 13.46784 | +0.880% | +2.799% |

Native external Q4 PPL 13.35034; full/eager Q4 13.33945. Up-first loses
to the matched paired placement by +5.396% (upper +7.616%) and to prior
HQZERO01-full by +3.289% (upper +6.000%). The primary hypothesis failed.
Independent purchasing works, but favoring a role globally or by parity
was not helpful here. These four fixed masks do not prove that any
possible token-conditioned role selector would fail. No timing or new
family. Same WSL hardware, data, graph and limits as the
[parent study](MISTRAL_RECOVERABLE_PAIRS.md).

The role metadata and run receipts remain in that study's `role-format/`
and `{rolefull,up,gate,checker,paired}/` directories. Rebuild the index
and chargeable policies with `scripts/index_recoverable_roles.py`; the
same scorer/reader accept role arms (reader: `--role-index`). The new
[fixed-stride replication](MISTRAL_FIXED_STRIDE_CONFIRMATION.md) tests
the unmodified original paired controller, not any of the role controls.
