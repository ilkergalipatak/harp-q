"""Fixed admission, never pre-read a child. Shortest purchased frames, then chunk ID."""


def admissions(pairs,sizes,ram,full,cap):
    bits=[b for pair in pairs for b in pair]
    if (len(sizes)!=len(bits) or not bits or any(b not in (0,1) for b in bits)
            or any(type(n)!=int or n<=0 or n%4096 for n in sizes) or not 0<=ram<=full or cap<=0):
        raise ValueError('invalid warm-start geometry')
    keys=[];used=0
    for i in sorted((i for i,b in enumerate(bits) if b),key=lambda i:(sizes[i],i)):
        if full-used<=cap:break
        if used+sizes[i]>ram:break
        keys.append(i);used+=sizes[i]
    if full-used>cap:raise ValueError('cannot fund exact warm endpoint from cold purchases')
    return tuple(keys)
