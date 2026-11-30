"""Admit a single dense FFN only on demand, never from planned future residency."""
from .k_anchor import WIDTH


def island_keys(key,index,host):
    if not key.endswith(".ffn_gate.weight"):return ()
    prefix=key[:-len("gate.weight")]
    keys=tuple(prefix+r+".weight" for r in ("gate","up","down"))
    if all(k in host and len(host[k])==len(WIDTH[index[k]["kind"]]) for k in keys):return keys
    return ()
