"""Fixed, retrospective sites. Coordinates are (zero-based position, layer)."""
import numpy as np
from .qlayer import micro_choices, micro_pages


def selected_sites(panel,length):
    if (panel,length)==('quarter-play64',16):return ((8,19),(8,20),(8,21),(8,22))
    if panel=='mc1-wiki' and length in (16,17,18,19):return ((0,20),(1,20))
    if (panel,length)==('free-play',31):return ((28,28),(29,28))
    if length not in (16,64) or panel not in ('wiki','play'):
        raise ValueError("unknown selector diagnostic")
    sites=((8,3),(19,8)) if panel=='wiki' else ((8,13),)
    return tuple((t,i) for t,i in sites if t<length)


def rows_in_call(sites,layer,start,width):
    return [(t,t-start) for t,i in sites if i==layer and start<=t<start+width]


def band_pair(energy,pair=(338,390)):
    micro_choices(energy)  # same finiteness and domain checks as the reference
    if energy.shape!=(448,):raise ValueError("expected one physical band vector")
    a,b=pair
    if a==b or not (0<=a<448 and 0<=b<448):raise ValueError('invalid band pair')
    ranks=np.argsort(np.argsort(-energy,kind='stable'))
    return dict(energy=energy[[a,b]].tolist(),signed_gap=float(energy[a]-energy[b]),ranks=ranks[[a,b]].tolist())


def describe(gate,perm,energy,bands,pages):
    if (gate.dtype!=np.float32 or gate.shape!=(14336,) or not np.isfinite(gate).all()
        or perm.dtype.kind not in 'iu' or not np.array_equal(np.sort(perm),np.arange(14336))
        or energy.shape!=(448,) or energy.dtype!=np.float64):
        raise ValueError("invalid selector tensors")
    chosen,_=micro_choices(energy)
    if not np.array_equal(chosen,bands) or not np.array_equal(micro_pages(bands),pages):
        raise ValueError("captured order disagrees with actual energy or archived pages")
    rank=np.argsort(-energy,kind='stable');a,b=map(int,rank[58:60])
    cpu=np.square(gate[perm].astype('f8')).reshape(448,32).sum(-1)
    return dict(last=a,first_out=b,gap=float(energy[a]-energy[b]),
                last_energy=float(energy[a]),first_out_energy=float(energy[b]),
                tied_at_cutoff=int((energy==energy[a]).sum()),
                cpu_order_equal=bool(np.array_equal(micro_choices(cpu)[0],bands)))


def contrast(left,right):
    g,p,e,b=left;h,q,f,c=right
    if not np.array_equal(p,q):raise ValueError("different channel grouping")
    d=g.astype('f8')-h
    ranked=[np.argsort(np.argsort(-v,kind='stable'))+1 for v in (e,f)]
    out,inc=(list(map(int,np.setdiff1d(x,y))) for x,y in ((b,c),(c,b)))
    return dict(changed_channels=int(np.count_nonzero(d)),gate_rms=float(np.sqrt(np.mean(d*d))),
                gate_max=float(np.max(np.abs(d))),left_only=out,right_only=inc,
                max_band_energy_delta=float(np.abs(e-f).max()),
                exchanges={str(i):dict(energies=[float(e[i]),float(f[i])],
                                       ranks_one_based=[int(r[i]) for r in ranked]) for i in out+inc})
