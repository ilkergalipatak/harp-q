"""Derive paired compact four-stage files without touching the original Granite release."""
import argparse
from pathlib import Path
import numpy as np
from audit_marian_bands import require
from harpq.granite_compact_pair import MAGIC,arena,describe,lengths,read_pair
from harpq.granite_progressive import name_for
from harpq.mistral_packing import native_checksum
from granite_rtn_stream import MANIFEST,open_reader
from prepare_granite_flat_control import save


def export(old,lib,out):
    _,reader=open_reader(old/'manifest.json',old/'pack',lib);crc=native_checksum(lib);records={};total=0
    buf=np.empty(reader.max_payload,'u1');aligned=arena();pack=out/'pack';pack.mkdir(mode=0o700)
    for l in range(24):
        for e in range(32):
            stages=[bytearray() for _ in range(4)]
            for side,part in enumerate(('input','output')):
                name=name_for(l,e,part);d,_,size=reader.load(name,4,buf)
                require(d==4,'missing source stages');offset=0
                for i in range(4):
                    end=offset+lengths(i)[side];stages[i].extend(buf[offset:end].tobytes());offset=end
                require(offset==size,'different projection geometry')
            key=f'l{l:02}_e{e:02}';chunks=list(map(bytes,stages));rec=describe(l,e,chunks,crc)
            file=pack/key
            with file.open('xb') as dst:
                for s in chunks:require(dst.write(s)==len(s),'short export')
            d,n,v=read_pair(file,l,e,rec,4,aligned,crc)
            require(d==4 and bytes(v)==b''.join(chunks),'reopened image differs from authenticated payload')
            total+=n;records[key]=rec
    require(len(records)==768 and total==1283457024,'bank geometry')
    return save(out/'index.json',dict(codec=MAGIC,source=MANIFEST,records=records,total=total))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('old','lib','out'):p.add_argument(n,type=Path)
    a=p.parse_args();print(export(a.old,a.lib,a.out))
