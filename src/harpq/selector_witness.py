"""Fixed, retrospective sites. Coordinates are (zero-based position, layer)."""
import numpy as np
from .qlayer import micro_choices, micro_pages


def selected_sites(panel,length):
    if length not in (16,64) or panel not in ('wiki','play'):
        raise ValueError("unknown selector diagnostic")
    sites=((8,3),(19,8)) if panel=='wiki' else ((8,13),)
    return tuple((t,i) for t,i in sites if t<length)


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
