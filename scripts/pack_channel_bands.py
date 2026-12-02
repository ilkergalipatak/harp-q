"""Losslessly transpose only B1 down-column refinements, never the base."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from audit_rank_budget import read
from audit_w2_first import BANK
from budget_scope import cgroup,save
from harpq.channel_bands import TAGS,band_frame,band_part
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.w2_first import size,unwrap
from qgroup_study import CRC


def run(a):
    cg=cgroup(4);meta=read(a.bank/'manifest.json',BANK)['matrices'];out={}
    if sha256_file(a.crc)!=CRC:raise ValueError('wrong checksum kernel')
    crc=native_checksum(a.crc)
    for n,m in sorted(meta.items()):
        if not n.endswith('.down_proj'):continue
        r,c=m['shape'];groups=c//128
        if (r,c)!=(4096,14336):raise ValueError('unexpected model')
        with ExitStack() as st:
            fs=[st.enter_context((a.bank/(n+'.'+t)).open('rb')) for t in TAGS]
            hs=[sha256() for _ in fs];buffers=[[bytearray() for _ in range(groups)] for _ in fs]
            for row in range(0,r,128):
                parent=bytes(32)
                for t,f,h,columns in zip(TAGS,fs,hs,buffers,strict=True):
                    z=f.read(size(c,t));v=unwrap(z,n,row,c,t,parent,crc);parent=sha256(z).digest();h.update(z)
                    for k,col in enumerate(columns):col.extend(band_part(v,t,c,k))
            if any(f.read(1) for f in fs) or [h.hexdigest() for h in hs]!=[m['sha'][t] for t in TAGS]:raise ValueError('original bank mismatch')
        parents=[sha256(v).digest() for v in buffers[0]];out[n]={'base':[h.hex() for h in parents]}
        for i,t in enumerate(TAGS[1:],1):
            with (a.out/(n+'.'+t)).open('xb') as f:
                for j,buf in enumerate(buffers[i]):
                    z=band_frame(n,j,i,parents[j],bytes(buf),crc);f.write(z);parents[j]=sha256(z).digest()
            out[n][t]=[h.hex() for h in parents]
    save(a.out/'catalog.json',dict(format='HQCB0001',source=BANK,matrices=out))
    save(a.out/'result.json',dict(catalog=sha256_file(a.out/'catalog.json'),scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),
                                  events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('bank','crc','out'):p.add_argument(n,type=Path)
    run(p.parse_args())
