"""Relocatable identity map for explicitly selected, project-owned Mistral helpers."""
from hashlib import sha256
from pathlib import Path

DIRECT=("budget_scope","certify_thin_common","execution","expand_gpu","first_banks",
        "laneio","live_banks","native_midpoint","one_gpu","one_tail","paired_gpu","paired_io",
        "run_lane_auth_clock","run_packed_thin","run_thin_mistral","run_thin_qfour",
        "score_gguf_control","score_mistral_anchor","thin_common_bank","thin_k_expand",
        "thin_memory","thin_packed_graph")
FALLBACK=("host_extents","lane_group_auth","lane_replication","thin_common","thin_packed","thin_step")
ALLOWED=frozenset((*DIRECT,*FALLBACK))


def gguf_reader_identity(root,initial):
    base=Path(root).resolve(strict=True);initial=Path(initial).resolve(strict=True)
    if initial.name!="__init__.py" or initial.parent.name!="gguf":
        raise ValueError("not the GGUF package entry")
    out={}
    for p in (initial,initial.parent/"gguf_reader.py"):
        path=p.resolve(strict=True)
        if path.parent!=initial.parent or not path.is_relative_to(base) or path.stat().st_size>2<<20:
            raise ValueError("unexpected vendored GGUF source")
        out[str(path.relative_to(base))]=sha256(path.read_bytes()).hexdigest()
    return out


def source_map(root,sources):
    base=Path(root).resolve(strict=True);items={}
    for name,p in sorted(sources.items()):
        if name not in ALLOWED:raise ValueError("not an allowlisted HARP helper")
        p=Path(p).resolve(strict=True)
        if p.name!=name+".py" or not p.is_relative_to(base) or not p.is_file() or p.stat().st_size>2<<20:
            raise ValueError("expected a project Python source beneath the experiment root")
        items[name]=(str(p.parent.relative_to(base)),sha256(p.read_bytes()).hexdigest())
    dirs=sorted({d for d,_ in items.values()})
    return {"directories":dirs,"modules":{n:[dirs.index(d),pin] for n,(d,pin) in items.items()}}
