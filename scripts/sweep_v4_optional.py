"""Read just the authenticated V4 role extents, reusing the fixed-buffer direct I/O client."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from budget_scope import cgroup
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.v4_host_io import offsets
from read_mistral_parent_sweep import measure

TRACE='81b95776c3d029369aedd3109023da38df6103e875476cea561944596412b5ae'


def specs(bank, trace):
    catalog=bank/'catalog.json'
    if sha256_file(trace)!=TRACE or sha256_file(catalog)!=VBANK:
        raise ValueError('wrong V4 trace/catalog')
    ts=json.loads(trace.read_text())['rows']
    layers=json.loads(catalog.read_text())['layers']
    result=[]
    for i in range(32):
        r=ts[str(i)]
        expected=offsets(r['ru'],r['rd'])
        if expected!=r['calls']:
            raise ValueError('rank does not reconstruct guest trace')
        tag=f'L{i:02d}';p=bank/(tag+'.joint');pages=layers[str(i)]['pages']
        with p.open('rb') as f:
            for off,sz,_,_ in expected:
                j,h=off//LEAF,sz//LEAF
                f.seek(off);raw=f.read(sz)
                pins=pages[j//4][2+j%4:2+j%4+h]
                if len(raw)!=sz or [sha256(raw[k:k+LEAF]).hexdigest() for k in range(0,sz,LEAF)]!=pins:
                    raise ValueError('unverified extent')
                result.append((tag,j,sz,p,sha256(raw).hexdigest(),off,448*LEAF))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','trace','out'):p.add_argument(k,type=Path)
    p.add_argument('lanes',type=int,choices=(1,8));a=p.parse_args();a.gib=4
    measure(a,cgroup(4),specs(a.bank,a.trace))
