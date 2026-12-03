"""Join one verified common extent to physical H2D, two edge checks and its expand."""
import struct


def first_fp32(source, kind):
    """Decode just lanes 0 and 1 of the first GGUF block, not a device matrix."""
    if kind=='Q4_K' and len(source)>=144:
        d,m=struct.unpack_from('<ee',source)
        values=[(d*(source[4]&63))*(x&15)-m*(source[8]&63) for x in source[16:18]]
    elif kind=='Q6_K' and len(source)>=210:
        d,=struct.unpack_from('<e',source,208)
        scale,=struct.unpack_from('b',source,192)
        values=[(d*scale)*(16*(source[128+i]&3)+(source[i]&15)-32) for i in (0,1)]
    else:raise ValueError("unsupported or short GGUF block")
    return struct.pack('<ff',*values)


def post_copy(events, kernel_end, request, reuse):
    # The synchronized read is the very next device activity after the consumer,
    # not an unrelated scalar transfer later in the forward (e.g. argmax).
    queue=sorted(v for v in events if v[1]>kernel_end and v[0]<reuse)
    if not queue:raise ValueError("missing post-consumer read")
    a,b,n,k=queue[0]
    if (not max(request,kernel_end)<=a<b<=reuse or (n,k)!=(8,'other_copy')
            or (len(queue)>1 and (queue[1][0]<b or queue[1][2:]==(8,'other_copy')))):
        raise ValueError("wrong or ambiguous post-consumer read")
    return b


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
