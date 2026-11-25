"""Frozen sampling, provenance and text-ordered statistics for the W4 confirmation."""
import numpy as np

CANDIDATE='418cf1bb4883e619529365b059761ca6feca989ba175cdf4de7a0de7d7d5c639'
CAL_AUDIT='0464412ae71c2a9e5d8fa7ba1b1758e7e760879ffa3418d1baf7a1ab6941070f'
PRIOR='863680cfd4b22429fb8715bc7e7a3fcbdb8bc19739e9af4bdf67a6ff79501065'
PROTOCOL='fad2c305a752eba2a0c02cc4bd6b41cc3ad67490d308228a626c256de323daf3'


def nearest_start(lo,hi,old):
    """Choose wholly inside [lo,hi), leaving 64 unused IDs next to every prior interval."""
    starts=np.arange(lo,hi-64)
    for first,end in old:
        starts=starts[(starts+65+64<=first)|(end+64<=starts)]
    if not starts.size:raise ValueError('no distinct 65-ID window in stratum')
    return int(starts[np.argmin(abs(starts-((lo+hi)//2-32)))])


def occurs(corpus,row):
    seq=np.asarray(corpus);row=np.asarray(row)
    if row.shape!=(65,) or seq.ndim!=1 or len(seq)<65:raise ValueError('invalid corpus or window')
    # The three cheap comparisons are only a filter; compare all 65 IDs to declare a duplicate.
    starts=np.flatnonzero((seq[:-64]==row[0]) & (seq[32:-32]==row[32]) & (seq[64:]==row[-1]))
    return any(np.array_equal(seq[i:i+65],row) for i in starts)


def confirmation_gate(w4,balanced):
    x,y=(np.asarray(a,dtype='f8') for a in (w4,balanced))
    if any(a.shape!=(128,64) or not np.isfinite(a).all() or a.min()<0 for a in (x,y)):
        raise ValueError('expected complete nonnegative losses in text order')
    rows=(y-x).mean(axis=1);blocks=rows.reshape(32,4).mean(axis=1)
    rng=np.random.Generator(np.random.PCG64(20261125))
    ci=np.quantile(blocks[rng.integers(0,32,(10000,32))].mean(1),[.025,.975])
    wins=int((rows<0).sum());avg=float(rows.mean())
    return dict(mean_delta=avg,wins=wins,ci95=ci.tolist(),blocks=blocks.tolist(),windows=rows.tolist(),
                **{'pass':bool(avg<=-.05 and wins>=96 and ci[1]<0)})
