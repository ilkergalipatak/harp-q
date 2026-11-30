"""One real expert, buffered filesystem fixture only; not a production reader or benchmark."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryFile

from granite_bundle_stages import INVENTORY
from harpq.granite_progressive import name_for
from harpq.granite_rtn_wire import projection_bill
from harpq.lazy_experts import bound_bytes


def sizes():
    prefix=[(0,0)]+[tuple(projection_bill(p,d)[0] for p in ("input","output")) for d in range(1,5)]
    return [tuple(b-a for a,b in zip(old,new)) for old,new in zip(prefix,prefix[1:])]


def fetch(fd,pins,have,want):
    """Assumes declared parent already verified, as separately exercised by this fixture."""
    if have not in (0,3) or want not in (1,2,3,4) or want<have:raise ValueError("invalid depth")
    dims=sizes();ends=[0]
    for pair in dims:ends.append(ends[-1]+sum(pair))
    size=os.fstat(fd).st_size
    if size not in ends[1:] or ends.index(size)<have:raise ValueError("partial or missing stage pair")
    actual=min(want,ends.index(size));off=ends[have];length=ends[actual]-off
    if not length:return actual,off,0
    image=os.pread(fd,length,off)
    if len(image)!=length:raise ValueError("short paired read")
    cursor=0
    for s in range(have,actual):
        for p,n in enumerate(dims[s]):
            if sha256(memoryview(image)[cursor:cursor+n]).hexdigest()!=pins[s][p]:
                raise ValueError("changed expert stage or projection")
            cursor+=n
    return actual,off,length


def fixture(index,pack,scratch):
    rows=bound_bytes(index,INVENTORY,600000).decode("ascii").splitlines()
    names=[name_for(0,0,part) for part in ("input","output")]
    entries=[rows[p].split() for p in range(2)]
    if any(row[0]!=name or len(row)!=5 for row,name in zip(entries,names)):
        raise ValueError("wrong expert inventory")
    pins=list(zip(entries[0][1:],entries[1][1:]))
    digest=sha256();checks=[]
    with TemporaryFile(dir=scratch) as out:
        for s,pair in enumerate(sizes()):
            for p,n in enumerate(pair):
                buf=bound_bytes(pack/f"{names[p]}.{s}",pins[s][p],n)
                if len(buf)!=n:raise ValueError("wrong stage size")
                out.write(buf);digest.update(buf)
            out.flush()
            reached=fetch(out.fileno(),pins,0,4)
            if reached!=(s+1,0,out.tell()):raise ValueError("not the largest complete prefix")
            checks.append(reached)
        prefixes=[fetch(out.fileno(),pins,0,d) for d in range(1,5)]
        suffix=fetch(out.fileno(),pins,3,4)
        if suffix[1:]!=(prefixes[2][2],prefixes[3][2]-prefixes[2][2]):raise ValueError("wrong W8 suffix")
    return dict(layer=0,expert=0,inventory=INVENTORY,layout_sha=digest.hexdigest(),
                prefix=prefixes,suffix=suffix,truncated=checks,buffered_fixture=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inventory","pack","scratch"):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(fixture(a.inventory,a.pack,a.scratch),sort_keys=True))
