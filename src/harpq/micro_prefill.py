"""Byte-only counterfactual for scheduling the same prompt layer-by-layer."""
import numpy as np

def clock_jobs():
    cells=((2,"wiki"),(4,"play"),(4,"wiki"),(2,"play"))
    first=[(0,g,a,key) for j,(g,key) in enumerate(cells) for a in
           (("serial","layer") if j%2==0 else ("layer","serial"))]
    return first+[(1,g,a,key) for _,g,a,key in reversed(first)]

def ttft_screen(pairs):
    if set(pairs)!={(g,k,r) for r,g,_,k in clock_jobs()} or any(len(row)!=2 or
            any(type(ns)!=int or ns<=0 for ns in row) for row in pairs.values()):
        raise ValueError("missing, duplicate or invalid TTFT pair")
    return all(5*layer<=4*serial for serial,layer in pairs.values())

def verified_base(history,sources,expected):
    if not expected or history!=expected or sources!=["disk"]*len(expected):
        raise ValueError("wrong mandatory projection order, depth, tier or byte count")
    return [sum(row[i] for row in history) for i in (2,3)]

def position_queue(trace,layers,count,position):
    if len(trace)!=layers*count or not 0<=position<count:
        raise ValueError("incomplete layerwise queue")
    rows=trace[position::count]
    if [r[0] for r in rows]!=list(range(layers)):raise ValueError("queue lost layer order")
    return rows


def prefill_bill(pages,base,*,row=8192,page=4096):
    ids=np.asarray(pages)
    if (ids.ndim!=3 or min(ids.shape)<1 or ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=3584
            or (np.diff(np.sort(ids.astype("i4"),axis=-1),axis=-1)==0).any()
            or len(base)!=len(ids) or any(len(b)!=2 or any(type(v)!=int or v<0 for v in b) for b in base)
            or any(type(v)!=int or v<=0 for v in (row,page))):
        raise ValueError("invalid prefill geometry or byte ledger")
    unique=[len(np.unique(layer)) for layer in ids.transpose(1,0,2)]
    rows=len(ids)*row;all_pages=ids.size*page
    return dict(serial_file_h2d=[sum(b[i] for b in base)+rows+all_pages for i in (0,1)],
                once_per_layer_file_h2d=[v+rows+all_pages for v in base[0]],
                also_union_file_h2d=[v+rows+sum(unique)*page for v in base[0]],
                peak_union_pages=max(unique))
