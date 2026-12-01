"""Weight-only W4 scale fitting; no new packet format or serving policy."""
from contextlib import ExitStack
from hashlib import sha256
import numpy as np
from .anchor_packets import _groups, _encode_groups, decode_stripe, encode_stripe, frame, read_matrix

GATES = {f'model.layers.{i}.mlp.gate_proj' for i in range(32)}


def check_gate_reads(matrices, actual):
    if (set(matrices)!=GATES or set(actual)!=GATES or
            any(matrices[n]['shape']!=[14336,4096] or actual[n]!=sum(matrices[n]['size'][:2])
                for n in GATES)):
        raise ValueError('expected one equal-budget W4 read from every gate')
    return sum(actual.values())


def physical_requests():
    return ([(i,2,False) for i in range(32)] +
            [(i,d,False) for i in (0,31) for d in (1,3,4)] +
            [(i,4,True) for i in (0,31)])


def expected_opens(depth, hole):
    if depth not in (1,2,3,4) or (hole and depth!=4):
        raise ValueError('unregistered gate-prefix request')
    return list(range(2 if hole else depth))


def encode(weight):
    g = _groups(weight)
    a = np.abs(g)
    original = (a.max(1)/7).astype('<f2')
    if not np.isfinite(original).all():
        raise ValueError('FP16 scale overflow')
    best = original.copy()

    def evaluate(scale):
        s = scale.astype('f4')[:,None]
        q = np.rint(a / np.where(s>0,s,1)).clip(0,7)
        # Match the FP32 decoder exactly; compare squared errors in FP64.
        difference = np.subtract(a, q*s, dtype='f8')
        return q, np.einsum('ij,ij->i', difference, difference)

    _, error = evaluate(original)
    for factor in (1., .875, .75):
        seed = (original.astype('f4') * factor).astype('<f2')
        q, seed_error = evaluate(seed)
        better = seed_error < error
        best[better], error[better] = seed[better], seed_error[better]
        numerator = np.einsum('ij,ij->i', a, q, dtype='f8')
        denominator = np.einsum('ij,ij->i', q, q, dtype='f8')
        update = np.divide(numerator, denominator, out=seed.astype('f8'),
                           where=denominator>0)
        # If an unconstrained optimum is not representable, retain its seed.
        rounded = np.where(update<=65504, update, seed).astype('<f2')
        _, trial = evaluate(rounded)
        better = trial < error
        best[better], error[better] = rounded[better], trial[better]
    return _encode_groups(g, best)


def decision(candidate, control):
    x,y = (np.asarray(v,dtype='f8') for v in (candidate,control))
    if any(v.shape!=(64,64) or not np.isfinite(v).all() or v.min()<0 for v in (x,y)):
        raise ValueError('expected two complete nonnegative development panels')
    delta = x-y
    suffix = delta[:,16:].mean(1)
    draws = np.random.Generator(np.random.PCG64(620476)).integers(0,64,(10000,64))
    upper = float(np.quantile(suffix[draws].mean(1),.95))
    return {'windows':64,'suffix_targets':3072,'suffix_nll':float(suffix.mean()),
            'suffix_upper95':upper,'prompt_nll':float(delta[:,:16].mean()),
            'all_nll':float(delta.mean()),'pass':bool(upper<0 and delta.mean()<=0)}


def pack_matrix(name, source, meta, stripe, dest, crc):
    if name not in GATES:
        raise ValueError('only Mistral gate projections may be replaced')
    rows, cols = meta['shape']
    sums=np.zeros((2,4),'f8')
    changed=0
    hashes=[sha256() for _ in range(4)]
    with ExitStack() as stack:
        files=[stack.enter_context((dest/f'{name}.{i}').open('xb')) for i in range(4)]
        for row,old,_ in read_matrix(source,name,meta,4,crc):
            w=stripe(row)
            if w.shape!=(128,cols) or old!=encode_stripe(w):
                raise ValueError('authenticated ordinary packet does not reproduce BF16 source')
            new=encode(w)
            changed+=int(np.count_nonzero(np.frombuffer(old[0],'<f2',cols)!=np.frombuffer(new[0],'<f2',cols)))
            parent=bytes(32)
            for i,body in enumerate(new):
                errs=[]
                for arm,parts in enumerate((old,new)):
                    diff=np.subtract(decode_stripe(parts[:i+1],cols),w,dtype='f8').reshape(-1,128)
                    sse=np.einsum('ij,ij->i',diff,diff)
                    if not np.isfinite(sse).all(): raise ValueError('nonfinite reconstruction')
                    sums[arm,i]+=sse.sum()
                    errs.append(sse)
                if i==1 and np.any(errs[1]>errs[0]): raise ValueError('W4 group regression')
                blob=frame(name,row,cols,i,parent,body,crc)
                files[i].write(blob);hashes[i].update(blob);parent=sha256(blob).digest()
        sizes=[f.tell() for f in files]
    if sizes!=meta['size']: raise ValueError('different stage budget')
    return (dict(shape=[rows,cols],size=sizes,sha=[h.hexdigest() for h in hashes]),
            dict(weights=rows*cols,changed_groups=changed,original_sse=sums[0].tolist(),
                 candidate_sse=sums[1].tolist()))
