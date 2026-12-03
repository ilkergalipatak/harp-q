"""Check current down extents against model identities, upload boundaries and CUPTI bytes."""
import json
import os
from pathlib import Path
import statistics
from audit_middle_proof import cell,load,H,jsonl,guarded_window,device_totals,compare_reads
from down_window import identify
from harpq.mistral_gguf_control import layout
from thin_common import extents
from stream_spans import without_device


def audit(root,mode):
    p=root/('down.'+mode);q=cell(p,mode,0);w=load(root/'witness.json')
    previous=root/'w.serial/addresses.jsonl';assert H(previous)==w['arms']['serial']['pins']['addresses.jsonl']
    a=jsonl(p/'addresses.jsonl');old=jsonl(previous);ev=jsonl(p/'temporal.jsonl')[9:]
    calls=jsonl(p/'common.jsonl');assert [r[0] for r in calls]==[40,41]
    index=Path(os.environ['TWIN'])/'common.json';assert H(index)==load(root/'screen.json')['index']
    reg=load(index);all_ext=extents(reg['rows'],reg['size']);spec=layout()
    down=[all_ext[spec[f'model.layers.{l}.mlp.down_proj'][0]] for l in range(32)]
    windows=[guarded_window(row[5],10_000_000) for row in a]
    with (p/'gpu.tsv').open() as f:h2d=device_totals(windows,f)
    with (p/'gpu.tsv').open() as f:gpu=[(int(s),int(e),int(n),k.strip()) for s,e,n,k in (l.split('\t') for l in f)]
    worker=load(p/'worker.json');stats=[];matched=pairs=0;ids=load(root/'screen.json')['by_layer']
    assert len(a)==len(old)==len(ev)==len(h2d)==18 and sum(h2d)==52876541952
    for i,(record,prior,tr,n) in enumerate(zip(a,old,ev,h2d,strict=True)):
        row,j,s,e,reads,_=record;assert record[:2]==prior[:2]==[40+i//9,i%9]
        step=worker['rows'][1+i//9]['steps'][j];assert n==step['projection_h2d'][0]+step['gates'][0]
        compare_reads(prior[4],reads,[],[])
        by=identify(reads,down,14,3735552);assert len(by)==32 if j==0 else {str(k):v for k,v in by.items()}==ids
        _,cc,up=calls[i//9];cc=[r for r in cc if s<=r[1]<e];up=[u for u in up if s<=u[1]<e]
        assert len(cc)==sum(kind=='common' for kind,_,_ in reads)
        assert [(x[2],x[3]) for x in cc]==[(off,z) for kind,off,z in reads if kind=='common']
        assert sum(x[-1] for x in up)==step['projection_h2d'][0]
        rs={r:y for tag,r,k,x,y in tr if tag=='read'}
        ends={r:y for tag,r,k,x,y in tr if tag=='verify' and k==1}
        device=[(x,y) for x,y,z,k in gpu if s<=x<e]
        transfers=[(x,y,z) for x,y,z,k in gpu if s<=x<e and k=='h2d']
        uploaded={u[0]:u for u in up};assert len(uploaded)==len(up)
        clocks=[0]*5;intervals=[]
        for h,(name,x,off,z,dr,dd,hs,he,y) in enumerate(cc):
            assert (off,z)==all_ext[spec[name][0]] and s<=x<=dr<dd<=hs<he<=y<=e
            if not j or not name.endswith('.mlp.down_proj'):continue
            l=int(name.split('.')[2]);assert by[l]==z;trigger=rs[l*14*8];last=ends[(l*14+13)*8]
            assert trigger<last<=x
            # Latest previous common read's H2D has returned before this layer's trigger.
            if h:assert uploaded[cc[h-1][0]][2]<=trigger
            else:assert s<trigger and not any(u0<s<u1 for _,u0,u1,_ in calls[i//9][2])
            _,u,v,nb=uploaded[name];assert u<=x<y<=v and nb==z
            assert h+1==len(cc) or v<=cc[h+1][1]
            copies=[(start,end,size) for start,end,size in transfers if start<v and end>y]
            exact=bool(copies) and all(y<=start<end<=v for start,end,_ in copies) and sum(c[2] for c in copies)==z
            matched+=int(exact);pairs+=1
            durations=[y-x,dd-dr,he-hs,last-trigger,min(last-trigger,y-x)]
            clocks=[a+b for a,b in zip(clocks,durations)];intervals.append((x,y))
        if j:
            assert len(intervals)==len(ids)
            stats.append(clocks+[without_device(intervals,device)])
    parent=load(root/'report.json');before=parent['cells'][mode+'.0']['data']
    old_steps=[t for v in before.values() for t in v[1]];new_steps=[t for v in q['data'].values() for t in v[1]]
    perturb=100*(statistics.median(new_steps)/statistics.median(old_steps)-1)
    return dict(mode=mode,parent=H(root/'report.json'),screen=H(root/'screen.json'),board=q['board'],host=q['host']['peak'],
            scope=q['scope'],h2d=sum(h2d),decode_pairs=pairs,exact_upload_windows=matched,perturb_pct=perturb,
            qualifies=matched==pairs and abs(perturb)<=10,
            mean_ms=dict(zip(('read_and_check','preadv','sha','opportunity','per_extent_min','without_device'),
                              [statistics.mean(c)/1e6 for c in zip(*stats,strict=True)],strict=True)),
            pins=dict(q['pins'],**{name:H(p/name) for name in ('common.jsonl','gpu.tsv','addresses.jsonl','temporal.jsonl')}))


if __name__=='__main__':
    import sys
    if not __debug__:raise RuntimeError('evidence checks require assertions')
    print(json.dumps(audit(Path.cwd(),sys.argv[1]),sort_keys=True))
