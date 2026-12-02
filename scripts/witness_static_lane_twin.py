"""Check metadata identities only: no inference, cache allocation or serving clock."""
import json

from clock_equal_cache import reference, write
from clock_protected_middle import LANE_ORACLE
from clock_three_bit_decode import env
from equal_cache_source import Q4_BANK
from harpq.integrity import sha256_file as digest
from harpq.static_lane_twin import fixed_groups, static_twin
from hashlib import sha256


def main():
    files = [(env("EQ")/"four.json", Q4_BANK), (env("P")/"oracle.json", LANE_ORACLE)]
    banks = []
    for f, pin in files:
        assert digest(f) == pin
        banks.append(json.loads(f.read_bytes())["matrices"])
    _, resident = reference("resident")
    chosen = [[resident["tensors"][f"model.layers.{i}.mlp.{role}_proj"][-1]
               for role in ("gate", "up")] for i in range(32)]
    n = static_twin(*banks, chosen)
    groups = list(fixed_groups())
    total = sum(g[2] for g in groups)
    cache = sum(g[2] for g in groups if g[3])
    write("static_witness.json", dict(schema="static-same-weight-witness-v1", matched=n,
          matrix_set=sha256("".join(h for row in chosen for h in row).encode()).hexdigest(),
          groups=[sum(i%2==k for i,j,b,hit in groups) for k in (0,1)],
          cached=[sum(i%2==k and hit for i,j,b,hit in groups) for k in (0,1)],
          compact_payload_bytes=total, planned_packed_cache_bytes=cache,
          planned_per_pass_bytes=total-cache, planned_per_pass_calls=sum(not g[3] for g in groups),
          latency_measured=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    main()
