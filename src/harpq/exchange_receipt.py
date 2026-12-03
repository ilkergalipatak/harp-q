"""Exact per-forward accounting for the frozen 99-group, 22-donor exchange."""
try:from .host_extents import validate_host_step as original
except ImportError:
    if __package__:raise
    from host_extents import validate_host_step as original

DESIGN="3890de80321025bec373824beba7f74f42618da70aa19fb68a888980850f7d45"
PAID, GROUPS, DONORS = 369819648, 99, 22


def check_step(r,j,expected):
    # Invert ONLY the preregistered transfer. The previous independent checker
    # still validates guest IO, both read classes, copy ledger, KV and scores.
    size,groups,donors=(PAID,GROUPS,DONORS) if j else (0,0,0)
    if (r["pairs"]!=[PAID,GROUPS] or r["pair_hits"]!=[size,groups]
            or r["ram_entries"]!=29-DONORS or r["ram_bytes"]!=400490496-PAID):
        raise ValueError("wrong simultaneously retained or reused groups")
    v=dict(r,ram_entries=r["ram_entries"]+DONORS,ram_bytes=r["ram_bytes"]+PAID,
           ram_hits=[r["ram_hits"][0]+size,r["ram_hits"][1]+donors],
           common=[r["common"][0]-size,r["common"][1]-donors],
           gates=[r["gates"][0]+size,r["gates"][1]+groups])
    original(v,j,expected)
