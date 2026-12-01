"""ME1: experimental lossless FP32 encoder control, not an HARP-Q residual packet."""
from hashlib import sha256
from math import prod


def shapes():
    dims={f'self_attn.{p}_proj':(512,512) for p in ('k','v','q','out')}
    dims.update(fc1=(2048,512),fc2=(512,2048),self_attn_layer_norm=(512,),final_layer_norm=(512,))
    return {k+'.'+tag:(d if tag=='weight' else (d[0],)) for k,d in dims.items() for tag in ('weight','bias')}


def layout(spec):
    rows=[];n=0
    if not spec:raise ValueError('empty encoder schema')
    for k,d in sorted(spec.items()):
        if not d or any(type(v)!=int or v<=0 for v in d):raise ValueError('invalid FP32 tensor shape')
        size=4*prod(d);rows.append([k,list(d),n,size]);n+=size
    return rows,n,(n+4095)//4096*4096


def inspect_record(data,n,crc):
    v=memoryview(data).cast('B')
    if n<=0 or len(v)!=(n+4095)//4096*4096 or any(v[n:]):raise ValueError('invalid ME1 length or padding')
    return dict(sha=sha256(v).hexdigest(),crc=crc(v),payload=n,file=len(v))


def check_record(data,n,expected,crc):
    if inspect_record(data,n,crc)!=expected:raise ValueError('wrong trained encoder record')


def decision(reference,candidate,resident_peak,stream_peak):
    saved=resident_peak-stream_peak
    return dict(exact=reference==candidate,saved_peak_bytes=saved,
                advance=reference==candidate and saved>=48<<20)
