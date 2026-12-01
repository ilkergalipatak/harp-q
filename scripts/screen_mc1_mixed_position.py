"""Regroup sealed per-lane work; prove conditional traffic only, not mixed-width GPU output."""
import argparse
import json
from pathlib import Path
from audit_micro_teacher import ledger,read,require
from audit_two_ready import report
from harpq.lazy_experts import bound_bytes
from harpq.mc1_late_clock import QUAL
from harpq.mc1_mixed_position import MixedPosition
from harpq.two_ready import decode_pair

CLOCK='291f1482dd02cdfecadf11e0ddcf6e18f62b00eb571d75438ed5595e00a20e7a'


def screen(root,study,down):
    old=read(study/'verified.json',CLOCK);pin=old['ledger']
    require(old==report(root,study,pin,gate=QUAL,mc1_down=down,delayed=True) and
            old['physical_exact'] and not old['advance'])
    files=ledger(study/'receipts.sha256',pin);out={}
    for tag,v in old['periods'].items():
        def evidence(name):
            key=tag+'/'+name+'.json';return json.loads(bound_bytes(study/key,files[key],3<<20))
        raw=evidence('stream');r=evidence('result');src=[[],[]]
        prompts=decode_pair(raw['request'])
        for s in r['steps']:
            for j,i in enumerate(s['lanes']):
                src[i].append((s['inputs'][j],s['emitted'][j],s['kv'][j],s['queues'][j]))
        # One private record per real lane emission; keep its layer/position queue unchanged.
        m=MixedPosition(prompts[0]);geometry=[];kv=[0,0];totals=[0,0];private=row_bytes=0
        while batch:=m.next('paired'):
            widths=[];n=len(geometry);template=r['steps'][0 if n==0 else 1]
            for k in (0,1):totals[k]+=sum(b[2+k] for b in template['base'])
            for i,ids in batch:
                inp,token,length,queues=src[i][len(m.tokens[i])]
                require(ids==inp and kv[i]+len(ids)==length and len(queues)==32*len(ids))
                widths.append([i,len(ids),kv[i],length]);kv[i]=length
                private+=sum(row[4] for row in queues);row_bytes+=8192*len(ids)
                m.accept(i,token)
            geometry.append(widths)
            if len(geometry)==2:m.admit(prompts[1])
        bill=[x+private+row_bytes for x in totals]
        cap=tag.split('-')[0][1:];order=v['order'];p=next(s for k,s in old['periods'].items()
                          if k.startswith('g'+cap+'-') and k.endswith('-paired') and s['order']==order)
        require(m.tokens==r['tokens'] and geometry[2]==[[0,1,17,18],[1,16,0,16]] and
                geometry[3]==[[0,1,18,19],[1,1,16,17]] and kv==[19,19] and
                (len(geometry),private,row_bytes,bill)==(6,p['optional'],p['embedding'],p['file_h2d']))
        out[tag]=dict(geometry=geometry,file_h2d=bill,private_refinement_page_bytes=private,
                      row_bytes=row_bytes,archives=r['archives'],tokens=m.tokens)
    return dict(clock=CLOCK,advance=True,physical_mixed_width=False,latency=False,tapes=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','study','down'):p.add_argument(n,type=Path)
    a=p.parse_args();print(json.dumps(screen(a.root,a.study,a.down),sort_keys=True,allow_nan=False))
