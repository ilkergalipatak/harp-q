"""Independent check of a queue's native operation addresses and completed byte lengths."""
def ranges(ids,band_bytes=65536):
    if (not ids or any(type(i) is not int or not 0<=i<224 for i in ids) or
            ids!=sorted(set(ids)) or type(band_bytes) is not int or band_bytes<=0 or band_bytes%4096):
        raise ValueError('invalid sorted band set')
    result=[]
    for i in ids:
        a=12288+i*band_bytes
        if result and sum(result[-1])==a:result[-1][1]+=band_bytes
        else:result.append([a,band_bytes])
    return result


def check_bill(bill,extents,depth):
    n=len(extents)
    cols={'submit_calls','max_batch','sqes','wait_calls','cqes','bytes'}
    if (depth not in (1,2,64) or set(bill)!=cols|{'trace'} or any(type(bill[k]) is not int for k in cols)
            or bill['trace']!=[[a,b,b] for a,b in extents] or bill['sqes']!=n or bill['cqes']!=n
            or bill['bytes']!=sum(b for _,b in extents) or not 1<=bill['submit_calls']<=n
            or not (n+bill['submit_calls']-1)//bill['submit_calls']<=bill['max_batch']<=min(depth,n)
            or bill['wait_calls']<0):
        raise ValueError('invalid SQE/CQE evidence')
