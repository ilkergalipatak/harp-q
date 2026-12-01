"""Trace-only pricing of a 59-band slot and its pinned mirror; no GPU timing."""
import numpy as np
from .qlayer import micro_pages

BAND_BYTES=8*4096


def cover(dirty,cap):
    """Cover dirty destinations, omitting the largest gaps; spans are half-open."""
    if type(cap)!=int or cap<1:raise ValueError('positive DMA limit required')
    if not len(dirty):return []
    if list(dirty)!=sorted(set(dirty)) or dirty[0]<0 or dirty[-1]>=59:raise ValueError('invalid dirty slots')
    gaps=[(dirty[i]-dirty[i-1]-1,i) for i in range(1,len(dirty)) if dirty[i]>dirty[i-1]+1]
    cuts=sorted(i for _,i in sorted(gaps,key=lambda z:(-z[0],z[1]))[:cap-1])
    return [(dirty[a],dirty[b-1]+1) for a,b in zip([0,*cuts],[*cuts,len(dirty)])]


def transition(prior,wanted):
    """Keep intersection in its old slots; assign sorted new IDs to sorted vacant slots."""
    def checked(ids):
        values=np.asarray(ids)
        if values.shape!=(59,) or values.dtype.kind not in 'iu':raise ValueError('expected 59 integer band IDs')
        s=set(map(int,values))
        if len(s)!=59 or min(s)<0 or max(s)>=448:raise ValueError('invalid band membership')
        return s
    need=checked(wanted);have=set() if prior is None else checked(prior)
    old=[None]*59 if prior is None else list(prior)
    dirty=[i for i,b in enumerate(old) if b not in need];reads=sorted(need-have)
    for i,b in zip(dirty,reads,strict=True):old[i]=b
    return tuple(old),reads,dirty


def screen(pages):
    p=np.asarray(pages)
    if p.ndim!=3 or p.shape[1:]!=(32,472) or not 16<=len(p)<=19 or p.dtype.kind not in 'iu':
        raise ValueError('expected complete MC1 physical decision tape')
    bands=p[...,::8]//8
    if not np.array_equal(p,micro_pages(bands)):raise ValueError('invalid eight-page groups')
    phases=[];unique=set()
    for step in range(len(p)-15):
        v=dict(read_bands=0,legacy_bands=0,source_extents=0,legacy_extents=0,legacy_copies=0,
               h2d_bands_1=0,h2d_bands_4=0,copies_1=0,copies_4=0)
        for layer in range(32):
            prev=None  # no hit across an acquisition boundary, even for coincident band IDs
            for t in (range(16) if step==0 else (15+step,)):
                wanted=bands[t,layer];prev,reads,dirty=transition(prev,wanted)
                unique.update((layer,int(b)) for b in wanted)
                if not reads:continue
                v['read_bands']+=len(reads);v['legacy_bands']+=59;v['legacy_copies']+=1
                v['source_extents']+=1+sum(b!=a+1 for a,b in zip(reads,reads[1:]))
                v['legacy_extents']+=1+int(np.count_nonzero(np.diff(np.sort(wanted))!=1))
                for cap in (1,4):
                    spans=cover(dirty,cap);v[f'copies_{cap}']+=len(spans)
                    v[f'h2d_bands_{cap}']+=sum(b-a for a,b in spans)
        phases.append(v)
    return dict(unique_bands=len(unique),phases=phases)
