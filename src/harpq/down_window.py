"""Find physical down-projection misses with an exclusive *same-layer* common-file window."""


def identify(reads,down,groups,size):
    if groups<=0 or size<=0 or len(set(map(tuple,down)))!=len(down):raise ValueError('invalid geometry')
    coupled=[(i,off,n) for i,(kind,off,n) in enumerate(reads) if kind=='coupled']
    if [(o,n) for i,o,n in coupled]!=[(j*size,size) for j in range(len(down)*groups)]:
        raise ValueError('incomplete or reordered coupled traversal')
    common=[(i,(off,n)) for i,(kind,off,n) in enumerate(reads) if kind=='common']
    eligible={}
    for layer,extent in enumerate(down):
        hits=[i for i,pair in common if pair==tuple(extent)]
        if not hits:continue  # resident: the experiment must not issue a new read
        start=coupled[layer*groups][0];last=coupled[(layer+1)*groups-1][0]
        limit=coupled[(layer+1)*groups][0] if layer+1<len(down) else len(reads)
        if len(hits)!=1 or not last<hits[0]<limit or any(start<i<hits[0] for i,_ in common):
            raise ValueError('shared common staging window is not exclusive')
        eligible[layer]=extent[1]
    return eligible
