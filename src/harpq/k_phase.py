"""Partition nested, synchronized wall intervals; no overlapping time in the output."""
def exclusive(rows,forward):
    if type(forward)!=int or forward<=0 or not rows:raise ValueError('missing forward clock')
    out=[0]*5
    for io,auth,planes,matrix,linear in rows:
        if not (min(io,auth)>=0 and io+auth<=planes<=matrix<=linear):raise ValueError('invalid nested intervals')
        for i,v in enumerate((io,auth,planes-io-auth,matrix-planes,linear-matrix)):out[i]+=v
    rest=forward-sum(out)
    if rest<0:raise ValueError('more component time than forward time')
    return [*out,rest]
