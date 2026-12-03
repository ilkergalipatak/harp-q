"""Join one verified common extent to physical H2D, two edge checks and its expand."""


def chain(events, read_end, edge_start, launch, reuse, size):
    if not 0 < read_end < edge_start < launch < reuse or size < 64:
        raise ValueError("invalid projection boundaries")
    chosen=sorted((a,b,n,k) for a,b,n,k in events if a < reuse and b > read_end
                  and (k in ('h2d','emit') or (k=='other_copy' and n==32)))
    copies=[v for v in chosen if v[3]=='h2d']
    edges=[v for v in chosen if v[3]=='other_copy']
    kernels=[v for v in chosen if v[3]=='emit']
    if (not copies or sum(v[2] for v in copies)!=size or len(edges)!=2 or len(kernels)!=1
            or chosen!=copies+edges+kernels or copies[0][0]<read_end or copies[-1][1]>edge_start
            or edges[0][0]<edge_start or kernels[0][0]<launch or kernels[0][1]>reuse
            or any(a>=b or (i and chosen[i-1][1]>a) for i,(a,b,_,_) in enumerate(chosen))
            or any(n<=0 for _,_,n,_ in copies)):
        raise ValueError("incomplete or ambiguous physical projection ownership")
    return copies[0][0],copies[-1][1],kernels[0][1]
