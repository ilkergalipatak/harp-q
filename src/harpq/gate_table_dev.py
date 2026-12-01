"""Fixed witness/model scopes and stage-major to stripe views for a numerical quality run."""
from .anchor_packets import length
from .mistral_gate_scale import decision


def compare(table,original,anchor):
    pairs={k:decision(table,c) for k,c in [('original',original),('anchor',anchor)]}
    return {'pairs':pairs,'advance':all(v['pass'] for v in pairs.values())}


def layers(scope):
    if scope=='witness': return (1,31)
    if scope=='development': return tuple(range(32))
    raise ValueError('unregistered gate scope')


def stripes(buf, rows, cols, depth):
    if rows<=0 or rows%128 or depth not in (1,2,3,4):
        raise ValueError('invalid gate geometry or depth')
    data=memoryview(buf).cast('B')
    count=rows//128
    widths=[length(cols,s) for s in range(depth)]
    if len(data)!=count*sum(widths): raise ValueError('wrong compact length')
    offsets=[count*sum(widths[:s]) for s in range(depth)]
    for j in range(count):
        yield tuple(data[o+j*w:o+(j+1)*w] for o,w in zip(offsets,widths))
