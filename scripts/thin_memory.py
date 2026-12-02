"""Choose only registered no-swap cgroups and record their actual kernel limits."""
import os
from budget_scope import cgroup_mib
try:
    from harpq.thin_step import host_limit
except ModuleNotFoundError as exc:
    if exc.name!="harpq.thin_step":raise
    from thin_step import host_limit


def bounds(cg):
    return [int((cg/k).read_text()) for k in ("memory.max","memory.swap.max")]


def host_scope():
    label=os.environ.get("THIN_HOST_MIB","4096")
    if label not in ("1536","4096"):
        raise ValueError("unregistered host limit")
    cg=cgroup_mib(int(label))
    host_limit(label,bounds(cg))
    return cg
