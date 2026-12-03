"""File-payload bytes entering/leaving Linux page cache, not disk transfers."""


def changes(a,b,size):
    n=(size+4095)//4096
    if (type(size)!=int or size<=0 or len(a)!=n or len(b)!=n
            or any(v.count(0)+v.count(1)!=n for v in (a,b))):
        raise ValueError('wrong mincore bitmap')
    tail=n*4096-size
    lost=sum(1 for x,y in zip(a,b) if x and not y)*4096-(tail if a[-1] and not b[-1] else 0)
    before=a.count(1)*4096-tail*a[-1]
    after=b.count(1)*4096-tail*b[-1]
    return dict(before=before,after=after,gained=after-before+lost,lost=lost)
