"""Screen stage-zero only, using the exact HQRA/grouped/MC1 sources of the generation worker."""
import argparse
import json
from pathlib import Path
import zlib

from audit_micro_teacher import read,require
from audit_micro_wire import MANIFEST,PKG
from harpq.anchor_residency import sizes
from harpq.down_generation import DOWNS,PACK,checked_down
from harpq.down_transport import BLOCK,base_bill,measure_bases
from harpq.integrity import sha256_file
from harpq.mistral_spec import names
from screen_down_transport import MID,check_stage,physical_cells

PARENT='ab95051b03f69afd39b0958446638819da330c67743cf55228ce202875a06cce'
STAGES='4bb66b901c6cc3c6b1ab0b42dc00990bc4a165b4702c6980f16d3f70ccb2eaad'


def sources(anchor,group,mc1):
    mats=read(anchor/'manifest.json',MANIFEST)['matrices']
    ups=read(group/'result.json',PKG)['matrices']
    downs=checked_down(mats,read(mc1/'manifest.json',PACK)['matrices'])
    require(set(mats)==names(True)[0] and set(ups)=={n for n in mats if n.endswith('.up_proj')})
    return [(anchor,{n:m for n,m in mats.items() if n not in ups and n not in downs},False),
            (group,ups,False),(mc1,downs,True)]


def measure(groups,lib):
    from harpq.mistral_packing import native_checksum
    from screen_k_attest import CRC
    require(sha256_file(lib)==CRC);crc=native_checksum(lib);rows={}
    for root,idx,mc1 in groups:rows.update(measure_bases(root,idx,mc1,crc))
    return dict(rows=rows,block=BLOCK,level=1,zlib=zlib.ZLIB_RUNTIME_VERSION,source=[MANIFEST,PKG,PACK])


def replay(measured,groups,mid,parent):
    old=read(parent/'verified.json',PARENT)
    earlier=read(parent/'stages.json',STAGES)
    require(old['advance'] is False and old['midpoint']==MID and earlier['pack']==PACK)
    require((measured['block'],measured['level'],measured['zlib'],measured['source'])==
            (BLOCK,1,earlier['zlib'],[MANIFEST,PKG,PACK]))
    mats={n:m for _,idx,_ in groups for n,m in idx.items()};rows=measured['rows']
    require(set(rows)==set(mats) and all(rows[n]==earlier['rows'][n][0] for n in DOWNS))
    for n,m in mats.items():check_stage(rows[n],sizes(m,1)[1])
    out={};cells=0
    for g,gpu,actual,_ in physical_cells(mid,mats):
        cells+=1;estimate=base_bill(rows,gpu,actual)
        if str(g) in out:require(out[str(g)]==estimate)
        out[str(g)]=estimate
    require(cells==4 and set(out)=={'2','4'})
    return dict(midpoint=MID,parent=PARENT,stages=len(rows),blocks=sum(v['blocks'] for v in rows.values()),
                caps=out,advance=all(s['advance'] for s in out.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='mode',required=True)
    for cmd in ('measure','replay'):
        a=subs.add_parser(cmd)
        for k in ('anchor','group','mc1'):a.add_argument(k,type=Path)
        if cmd=='measure':a.add_argument('crc',type=Path)
        else:
            for k in ('mid','parent','stages'):a.add_argument(k,type=Path)
            a.add_argument('pin')
    args=p.parse_args();groups=sources(args.anchor,args.group,args.mc1)
    report=(measure(groups,args.crc) if args.mode=='measure' else
            replay(read(args.stages,args.pin),groups,args.mid,args.parent))
    print(json.dumps(report,sort_keys=True,allow_nan=False))
