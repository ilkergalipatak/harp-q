"""Join borrowed CPU buffer identity to actual read, proof, CUDA copy and release."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import audit_middle_proof as prior
from audit_group_lookahead import cell as original,load,jsonl,H,guarded_window,device_totals,compare_reads
from harpq.mistral_gguf_control import layout
from thin_common import extents
from thin_common_bank import INDEX,SEALS
from stream_spans import without_device,_union

PARENT='1511de79a2cc5971fa634c61c564d42121363af59a9ad278fcd5731ce6d28a51'
PROFILE='d90da7249c4c48aaf1983bb5a97b4d9f1b3fce3492dd0548cd565df4bb5b91c8'


def cell(p,mode,b):
    v=original(p,'ahead',b)
    assert load(p/'loan-mode.json')==dict(mode=mode,epochs=0 if mode=='base' else 27,
                           count=0 if mode=='base' else 216,scope=v['scope'])
    v['pins']['mode']=H(p/'loan-mode.json');return v


def clock():
    with patch.object(prior,'cell',cell),patch.object(prior,'B',PARENT):return prior.clock()


def witness():
    mp=Path(os.environ['MP']);assert H(mp/'report.json')==PARENT and H(mp/'down-profile.json')==PROFILE
    profile=load(mp/'down-profile.json');assert profile['qualifies']
    parent=mp/'down.base';pins=profile['pins']
    for n in ('addresses.jsonl','gpu.tsv'):assert H(parent/n)==pins[n]
    baseline=jsonl(parent/'addresses.jsonl')
    with (parent/'gpu.tsv').open() as f:oldbytes=device_totals([guarded_window(x[5],10_000_000) for x in baseline],f)
    ix=Path(os.environ['TWIN'])/'common.json';sp=Path(os.environ['DTH'])/'common-seals.json'
    assert H(ix)==INDEX and H(sp)==SEALS
    m=load(ix);catalog=extents(m['rows'],m['size']);seals=load(sp);spec=layout();out={};scopes=set()
    for mode in ('serial','early'):
        p=Path('w.'+mode);v=cell(p,mode,0);assert v['scope'] not in scopes;scopes.add(v['scope'])
        aa=jsonl(p/'addresses.jsonl');tt=jsonl(p/'temporal.jsonl');ll=jsonl(p/'loans.jsonl')
        assert len(aa)==18 and len(tt)==len(ll)==27
        windows=[guarded_window(x[5],10_000_000) for x in aa]
        with (p/'gpu.tsv').open() as f:physical=device_totals(windows,f)
        assert physical==oldbytes and sum(physical)==52876541952
        with (p/'gpu.tsv').open() as f:gpu=[(int(s),int(e),int(n),k.strip()) for s,e,n,k in (l.split('\t') for l in f)]
        work=load(p/'worker.json');stats=[];early=full=0
        for i,(a,old,tr,(epoch,records),h2d) in enumerate(zip(aa,baseline,tt[9:],ll[9:],physical,strict=True)):
            row,j,s,e,reads,g=a;assert old[:2]==[row,j]==[40+i//9,i%9] and epoch==9+i
            compare_reads(old[4],reads,[],[])
            step=work['rows'][1+i//9]['steps'][j]
            assert g[2:4]==[s,e] and e-s==step['ns'] and sum(x[2] for x in reads)==step['guest']
            assert h2d==step['projection_h2d'][0]+step['gates'][0]
            assert len(records)==(9 if j else 0)
            base={r:y for tag,r,k,x,y in tr if tag=='verify' and k==0}
            mid={r:y for tag,r,k,x,y in tr if tag=='verify' and k==1}
            assert len(base)==len(mid)==448
            spans=[];joint=wait=covered=disk=sha=0;prev=s
            events=[(x,y,z,k) for x,y,z,k in gpu if s<=x<e]
            for l,rec in enumerate(records,23):
                name=f'model.layers.{l}.mlp.down_proj';wire=spec[name][0];off,n=catalog[wire]
                assert rec['key']==[epoch,l,name,off,n,seals[wire],32*epoch+l]
                trigger,start,end,demand,join,up,release=[rec[k] for k in ('trigger','start','end','demand','joined','uploaded','released')]
                off2,n2,dr,dd=rec['disk'];hs,he=rec['sha']
                assert [off2,n2]==[off,n] and reads.count(['common',off,n])==1
                assert prev<=base[l*112]<=trigger<=start<=dr<dd<=hs<he<=end<=join<=up<=release<=e
                assert trigger<=mid[(l*14+13)*8]<=demand<=join
                assert join<=rec['framework_return']<=up
                copies=[(x,y,z) for x,y,z,k in events if k=='h2d' and x<up and y>join]
                assert copies and all(join<=x<y<=up for x,y,_ in copies) and sum(z for _,_,z in copies)==n
                if mode=='serial':assert demand<=start
                early+=int(start<demand);full+=int(end<=demand);prev=release
                wait+=join-demand;covered+=max(0,min(demand,end)-start);disk+=dd-dr;sha+=he-hs
                spans.append((start,end))
            if j:
                duration=_union(spans);joint=duration-without_device(spans,[(x,y) for x,y,z,k in events])
                stats.append([duration,disk,sha,covered,wait,joint])
        assert len(stats)==16 and (early==0 if mode=='serial' else early>0)
        out[mode]=dict(early=early,ready=full,loans=144,h2d=sum(physical),board=v['board'],host=v['host']['peak'],scope=v['scope'],
              mean_ms=dict(zip(('read_and_proof','preadv','sha','before_demand','join','with_device'),(np.mean(stats,axis=0)/1e6).tolist())),
              pins=dict(v['pins'],**{n:H(p/n) for n in ('addresses.jsonl','gpu.tsv','temporal.jsonl','loans.jsonl')}))
    return dict(profile=PROFILE,parent=PARENT,arms=out)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps({'witness':witness,'clock':clock}[sys.argv[1]](),sort_keys=True,allow_nan=False))
