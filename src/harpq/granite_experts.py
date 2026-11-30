"""Publisher BF16 envelope control: address an original Granite expert, without packing."""
from hashlib import sha256
import json
import math
import os
from struct import unpack
from .publication_assets import GRANITE
from .marian_assets import verify_asset


def expert_indices(sizes):
    if (len(sizes)!=32 or any(type(v)!=int or v not in (0,1) for v in sizes) or sum(sizes)!=8):
        raise ValueError("expected one decoder token routed to eight distinct experts")
    return [i for i,count in enumerate(sizes) if count]


def offsets(start, shape, expert):
    if (type(start)!=int or start<0 or tuple(shape) not in ((32,1024,1024),(32,1024,512))
            or type(expert)!=int or expert not in range(32)):
        raise ValueError("invalid BF16 expert slice")
    width=math.prod(shape[1:])*2
    return start+expert*width,width


def tensor_bytes(assets, entry, expert=None):
    file, start, shape, pins = entry
    if file not in GRANITE[2] or not file.endswith(".safetensors"):
        raise ValueError("invalid source shard")
    if expert is None:
        off,size = start,2*math.prod(shape)
    else:
        off,size = offsets(start,shape,expert)
    fd=os.open(assets/file,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        data=os.pread(fd,size,off)
    finally:
        os.close(fd)
    if len(data)!=size:
        raise ValueError("short tensor read")
    return data


def inventory(assets):
    files=GRANITE[2]
    for name,spec in files.items():
        verify_asset(assets/name,*spec)
    index=json.loads((assets/"model.safetensors.index.json").read_bytes())
    tensors={}; total=0
    for file in sorted(set(index["weight_map"].values())):
        if file not in files or not file.endswith(".safetensors"):
            raise ValueError("unexpected shard")
        with (assets/file).open("rb") as f:
            size=unpack("<Q",f.read(8))[0]
            if not 1<=size<=1<<20:
                raise ValueError("unexpected header")
            header=json.loads(f.read(size))
        end=0
        entries=sorted(((k,v) for k,v in header.items() if k!="__metadata__"),key=lambda kv:kv[1]["data_offsets"])
        for key,v in entries:
            lo,hi=v["data_offsets"]; shape=v["shape"]
            if (lo!=end or v["dtype"]!="BF16" or hi-lo!=2*math.prod(shape)
                    or index["weight_map"].get(key)!=file or key in tensors):
                raise ValueError("unexpected tensor inventory")
            entry=[file,8+size+lo,shape,[]]
            chunks=range(32) if len(shape)==3 else (None,)
            for e in chunks:
                entry[3].append(sha256(tensor_bytes(assets,entry,e)).hexdigest())
            tensors[key]=entry;total+=hi-lo;end=hi
        if end+8+size!=files[file][0]:
            raise ValueError("unaccounted shard bytes")
    expected={f"model.layers.{i}.block_sparse_moe.{name}_linear.weight" for i in range(24) for name in ("input","output")}
    if (set(tensors)!=set(index["weight_map"]) or {k for k,v in tensors.items() if len(v[3])==32}!=expected
            or total!=index["metadata"]["total_size"] or total!=2669250560):
        raise ValueError("incomplete model")
    return dict(revision=GRANITE[1], weight_bytes=total, tensors=tensors)
