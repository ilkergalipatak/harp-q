"""Measure on WSL; replay the aggregate from per-stage counts and four sealed physical traces."""
import argparse
import json
from pathlib import Path
import zlib

from audit_micro_teacher import ledger,read,require,warm_traffic
from audit_micro_wire import MANIFEST,PKG
from harpq.anchor_packets import length
from harpq.anchor_residency import choose_slots,expected_step,sizes
from harpq.down_generation import DOWNS,PACK,checked_down
from harpq.down_transport import BLOCK,counterfactual,measure_stage
from harpq.integrity import sha256_file
from harpq.mistral_cell_pack import down_levels
from harpq.qsmall import admission_limits

MID='1c59e8250c9ed0d7bb9dc88e059fa582687845a9309e3a170139e662d588495e'


def measure(pack,lib):
    import numpy as np
    from harpq.mistral_cell_reader import CellReader
    from harpq.mistral_packing import native_checksum
    from screen_k_attest import CRC
    mats=read(pack/'manifest.json',PACK)['matrices']
    require(set(mats)==DOWNS and sha256_file(lib)==CRC)
    rd=CellReader(pack,mats,direct=True,checksum=native_checksum(lib))
    buf=np.empty(rd.max_payload,'u1');rows={}
    try:
        for i in range(32):
            name=f'model.layers.{i}.mlp.down_proj';rows_n,c=mats[name]['shape']
            dep=4 if i in (1,24,29,30) else 3
            used,file_bytes,n=rd.load(name,dep,buf)
            require(used==dep and (file_bytes,n)==sizes(mats[name],dep))
            pos=0;rows[name]=[]
            for j in range(dep):
                end=pos+rows_n//128*length(c,j)
                rows[name].append(measure_stage(buf[pos:end]));pos=end
            require(pos==n)
    finally:rd.close()
    return dict(pack=PACK,block=BLOCK,level=1,zlib=zlib.ZLIB_RUNTIME_VERSION,rows=rows)


def physical_cells(mid,mats):
    q=read(mid/'verified.json',MID);pins=ledger(mid/'receipts.sha256',q['ledger'])
    for tag,p in q['periods'].items():
        if '-physical-' not in tag:continue
        g=int(tag[1]);name=tag+'/result.json'
        r=read(mid/name,pins[name]);work=r['panels']['own']
        history=work['prefill']['base_history']
        plan={n:d for n,d,_,_ in history}
        require(len(history)==len(plan)==224 and all(sizes(mats[n],d)==(f,b) for n,d,f,b in history))
        slots=choose_slots(mats,plan,*admission_limits(g)[:2])
        require(r['pool']=={t:sum(b for tier,_,b in slots.values() if tier==t) for t in ('gpu','ram')})
        steps=work['steps'];require(len(steps)==3 and len(p['h2d_bounds'])==len(steps))
        for s,bound in zip(steps,p['h2d_bounds'],strict=True):
            require(s['base']==expected_step(mats,plan,slots,True) and warm_traffic(s)[1]==bound['actual'])
        bills={warm_traffic(s)[1] for s in steps};require(len(bills)==1)
        yield g,{n for n,(t,_,_) in slots.items() if t=='gpu'},bills.pop(),plan


def check_stage(v,expected):
    plain=v['plain'];nb=(plain+BLOCK-1)//BLOCK
    require(plain==expected and v['blocks']==nb and 0<=v['raw_blocks']<=nb and
            4*nb<v['wire']<=plain+4*nb and len(bytes.fromhex(v['sha']))==32)


def replay(measured,mid,anchor,group,mc1):
    mats=read(anchor,MANIFEST)['matrices']
    mats.update(read(group,PKG)['matrices'])
    mats.update(checked_down(mats,read(mc1,PACK)['matrices']))
    rows=measured['rows'];require(set(rows)==DOWNS and
        (measured['pack'],measured['block'],measured['level'])==(PACK,BLOCK,1))
    down_levels({n:len(v) for n,v in rows.items()})
    for n,stages in rows.items():
        h,c=mats[n]['shape']
        for j,v in enumerate(stages):check_stage(v,h//128*length(c,j))
    out={}
    for g,gpu,actual,plan in physical_cells(mid,mats):
        require(all(plan[n]==len(v) for n,v in rows.items()))
        estimate=counterfactual(rows,gpu,actual)
        if str(g) in out:require(out[str(g)]==estimate)
        out[str(g)]=estimate
    require(set(out)=={'2','4'})
    return dict(midpoint=MID,pack=PACK,caps=out,advance=all(v['advance'] for v in out.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='mode',required=True)
    m=subs.add_parser('measure');m.add_argument('pack',type=Path);m.add_argument('crc',type=Path)
    a=subs.add_parser('replay');a.add_argument('measured',type=Path);a.add_argument('pin')
    for k in ('mid','anchor','group','mc1'):a.add_argument(k,type=Path)
    args=p.parse_args()
    report=(measure(args.pack,args.crc) if args.mode=='measure' else replay(read(args.measured,args.pin),
        args.mid,args.anchor,args.group,args.mc1))
    print(json.dumps(report,sort_keys=True,allow_nan=False))
