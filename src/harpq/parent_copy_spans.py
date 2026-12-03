"""Bill the original authenticated bytearray materializations, excluding H2D and proof."""
SIZES=(2621440,1114112,983040)


def charge(log,hit,*,layers=32,groups=14):
    ns=[0]*3;paid=[0]*3;parents=[];tails=[];prev=0
    for row,k,slot,n,a,b in log:
        if (k not in (0,1,2) or row<0 or row%8 or n!=SIZES[k] or not prev<=a<b
                or slot!=(2 if k==2 else row//8%2)):
            raise ValueError('wrong buffer, size or overlapping copy')
        ns[k]+=b-a;paid[k]+=n;prev=b
        if k==2:tails.append(row)
        else:parents.append((row,k))
    if parents!=[(i*8,k) for i in range(layers*groups) for k in (0,1)]:
        raise ValueError('missing or reordered parent')
    if tails!=[i*8 for i in range(layers*groups) if not hit and not i//groups%2]:
        raise ValueError('unexpected terminal copy')
    return ns,paid
