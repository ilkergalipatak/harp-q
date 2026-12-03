"""Canonical census index with explicit contiguous extents per pack."""
from struct import Struct

HEADER=Struct("<8sQ48x")
ENTRY=Struct("<IB3xQQ32s8x")
MAGIC=b"HQGTIDX1"


def make_index(rows):
    data=HEADER.pack(MAGIC,len(rows))+b"".join(ENTRY.pack(*row) for row in rows)
    return data+bytes(-len(data)%4096)


def parse_index(data, sizes):
    if len(data)<HEADER.size:raise ValueError("short index")
    magic,count=HEADER.unpack_from(data)
    end=HEADER.size+count*ENTRY.size
    if magic!=MAGIC or len(data)!=(end+4095)//4096*4096:raise ValueError("wrong index geometry")
    rows=list(ENTRY.iter_unpack(data[HEADER.size:end]))
    if make_index(rows)!=data:raise ValueError("noncanonical catalog")
    positions=dict.fromkeys(sizes,0); result={}
    for k,s,o,n,d in rows:
        if (k,s) in result or s not in sizes or o!=positions[s] or not n or n%4096 or o+n>sizes[s]:
            raise ValueError("invalid, duplicate or overlapping extent")
        result[k,s]=o,n,d
        positions[s]+=n
    if positions!=sizes:raise ValueError("catalog does not cover its pack")
    return result
