"""Layer-local compact placement and replay validation for one known 64-ID history."""
def chunks():
    return [(0,16)]+[(p,1) for p in range(16,64)]


def arenas(payloads):
    layers=[{} for _ in range(32)];ends=[0]*32
    for name,size in sorted(payloads.items()):
        parts=name.split('.')
        if len(parts)<4 or parts[:2]!=['model','layers'] or type(size)!=int or size<=0:
            raise ValueError('invalid compressed projection')
        i=int(parts[2])
        if not 0<=i<32:raise ValueError('invalid decoder layer')
        layers[i][name]=('gpu',ends[i],size)
        ends[i]+=size
    if any(len(row)!=7 for row in layers):raise ValueError('incomplete seven-projection layer')
    return layers,max(ends)


def verify_visits(visits,cold):
    if len(visits)!=49 or len(cold)!=7 or any(len(r)!=4 or min(r[2:])<=0 for r in cold):
        raise ValueError('incomplete cold layer or causal traversal')
    hits=[[n,d,0,0] for n,d,_,_ in cold]
    for j,(history,sources) in enumerate(visits):
        if history!=(cold if not j else hits) or sources!=['gpu' if j else 'disk']*7:
            raise ValueError('changed acquisition or repeated read in this layer')
    return [sum(r[k] for r in cold) for k in (2,3)]
