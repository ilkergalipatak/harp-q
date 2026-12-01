"""Check all selected weights, stage chain integrity, and the file/transfer bills without a GPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from audit_granite_flat_control import HQ,ROUTES
from audit_marian_bands import GPU,read,require
from harpq.granite_compact_pair import MAGIC,arena,lengths,link,read_pair
from harpq.granite_progressive import CRC_LIB,name_for
from harpq.granite_rtn_wire import projection_bill
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from run_granite_compact_pair import plan

INDEX='cdac7dc19cd25d43acc9db60d160c59cdc65bde337f8b5fcaa9a526466e807e9'
GOLD='708de1d082bc76f34d39da8eaeca100beec1db375857dfc3e0a5157cff691b9c'
FLAT='a0cc5b78fe998111b65f2b80746d58f296291874dc6a66dec3712d374492159f'


def faults(q,lib):
    from harpq.mistral_packing import native_checksum
    require(sha256_file(lib)==CRC_LIB,'CRC');crc=native_checksum(lib)
    idx=read(q/'index.json',INDEX);key='l00_e00';rec=idx['records'][key];buf=arena()
    raw=(q/'pack'/key).read_bytes();cuts=[0]
    for i in range(4):cuts.append(cuts[-1]+sum(lengths(i)))
    result={}
    with tempfile.TemporaryDirectory(dir=q) as tmp:
        p=Path(tmp)/key
        def load():return read_pair(p,0,0,rec,4,buf,crc)[0]
        for depth in range(1,5):
            p.write_bytes(raw[:cuts[depth]]);result[str(depth)]=load()
            require(result[str(depth)]==depth,'wrong live fallback')
        for label,data,kind in [('partial',raw[:-1],ValueError),('gap',raw[:cuts[1]]+raw[cuts[2]:],ValueError),
                                ('corrupt',raw[:-1]+bytes([raw[-1]^1]),ValueError),
                                ('empty',b'',ValueError),('absent',None,FileNotFoundError)]:
            if data is None:p.unlink()
            else:p.write_bytes(data)
            try:load()
            except kind:result[label]=kind.__name__
            else:raise ValueError('invalid compact file accepted: '+label)
    return result


def audit(q,workers,root):
    idx=read(q/'index.json',INDEX);groups=plan(read(root/'routes.json',ROUTES))
    gold=read(root/'run/progressive.json',GOLD)['rows'];flat=read(root/'result.json',FLAT)
    require((idx['codec'],idx['source'],idx['total'],len(idx['records']))==(MAGIC,HQ,1283457024,768),'index')
    for l in range(24):
        for e in range(32):
            parent='00'*32
            for i,r in zip(range(4),idx['records'][f'l{l:02}_e{e:02}'],strict=True):
                require(r['parent']==parent and r['link']==link(l,e,i,r['crc'],parent,r['sha']),'bad stage')
                parent=r['link']
    ledger=q/'run/workers.sha256';require(sha256_file(ledger)==workers,'worker ledger')
    entries=[s.split() for s in ledger.read_text().splitlines()]
    require([n for _,n in entries]==['original.json','compact.json'],'wrong independent workers')
    prev=0;scope=None;boot=None;base=[];summary={}
    for i,(pin,name) in enumerate(entries):
        w=read(q/'run'/name,pin);mode=w['mode'];verify_admission(GPU,w['idle'])
        require((w['gpu'],w['routes'],w['source'],mode,w['host'],w['swap'],w['torch'],w['cuda'])==
                (GPU,ROUTES,INDEX if i else HQ,'compact' if i else 'original',4<<30,0,'2.7.1+cu126','12.6')
                and scope!=w['scope'] and w['scope'].startswith('run-') and boot in (None,w['boot'])
                and prev<=w['begin']<w['end'] and 0<w['peak']<=w['host'],'worker admission')
        prev=w['end'];scope=w['scope'];boot=w['boot'];charges=[]
        for k,(target,observed) in enumerate(zip(groups,w['groups'],strict=True)):
            pair=[];reads=f=h=0
            for j,((l,e,d),row) in enumerate(zip(target,observed['calls'],strict=True)):
                nr,fr,hr=row[3:6]
                old=[projection_bill(p,d) for p in ('input','output')]
                body=sum(v[1] for v in old)
                require(row[:3]==[l,e,d] and [nr,fr,hr]==[1 if i else 2*d,body if i else sum(v[0] for v in old),body]
                        and len(row[6:])==2 and all(len(bytes.fromhex(v))==32 for v in row[6:]),'bad pair')
                if k<2:
                    for side,p in enumerate(('input','output')):
                        oldrow=gold[k]['calls'][2*j+side]
                        require(oldrow[:2]==[name_for(l,e,p),2*d] and oldrow[-1]==row[6+side],'different prior weights')
                pair.extend(row[6:]);reads+=nr;f+=fr;h+=hr
            if i:require(base[k]==pair,'changed compact GPU bits')
            else:base.append(pair)
            require(observed['guest']>=f,'guest bill')
            charges.append(dict(projections=len(pair),reads=reads,file=f,h2d=h,guest=observed['guest']))
        summary[mode]=charges
    bank=idx['total'];side=(q/'index.json').stat().st_size
    return dict(index=INDEX,workers=workers,flat=FLAT,bank=bank,bank_with_sidecar=bank+side,sidecar=side,
                existing_totals={k:c['bank']+(flat['hq_sidecar'] if k=='progressive' else flat['images_sidecar'])
                                 for k,c in flat['cells'].items()},
                groups=summary,matched_selected=sum(map(len,base[:2])),matched_boundary=len(base[2]),timing=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('q',type=Path);p.add_argument('--workers')
    p.add_argument('--root',type=Path);p.add_argument('--probe',type=Path);a=p.parse_args()
    print(json.dumps(faults(a.q,a.probe) if a.probe else audit(a.q,a.workers,a.root),sort_keys=True,allow_nan=False))
