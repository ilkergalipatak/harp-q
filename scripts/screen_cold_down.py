"""Conditional prefill screen. Read two sealed observations; no GPU or new text."""
import json
import os
from pathlib import Path
from audit_down_loan import H,load,jsonl,PROFILE,compare_reads
from cold_down_screen import cost
from down_window import identify
from harpq.mistral_gguf_control import layout
from thin_common import extents
from thin_packed import placement


def screen(root):
    parent=load(root/'report.json');ext=load(root/'external/report.json')
    assert ext['parent']==H(root/'report.json') and all(v['pass'] for v in parent['comparisons'].values())
    if ext['comparison']['pass']:raise ValueError('native gate passed: do not tune this panel')
    w=load(root/'witness.json');assert parent['witness']==H(root/'witness.json')
    old=Path(os.environ['MP']);assert H(old/'down-profile.json')==PROFILE
    ref=old/'down.base';prior=load(old/'down-profile.json')['pins'];now=root/'w.early'
    for d,pins,names in ((ref,prior,('addresses.jsonl','temporal.jsonl','common.jsonl','gpu.tsv')),
                         (now,w['arms']['early']['pins'],('addresses.jsonl','temporal.jsonl'))):
        for n in names:assert H(d/n)==pins[n]
    reg=Path(os.environ['TWIN'])/'common.json';assert H(reg)==load(old/'screen.json')['index']
    ix=load(reg);sizes=extents(ix['rows'],ix['size']);spec=layout()
    names=[f'model.layers.{l}.mlp.down_proj' for l in range(32)]
    down=[sizes[spec[n][0]] for n in names]
    before=jsonl(ref/'addresses.jsonl');after=jsonl(now/'addresses.jsonl')
    t0=jsonl(ref/'temporal.jsonl')[9:];t1=jsonl(now/'temporal.jsonl')[9:];hist=jsonl(ref/'common.jsonl')
    with (ref/'gpu.tsv').open() as f:gpu=[(int(x),int(y),int(n)) for x,y,n,k in (l.split() for l in f) if k=='h2d']
    rows=[]
    for h in range(2):
        i=h*9;row=40+h;r,j,s,e,reads,_=before[i];r1,j1,cs,ce,actual,_=after[i]
        assert (r,j)==(r1,j1)==(row,0) and hist[h][0]==row;compare_reads(reads,actual,[],[])
        assert identify(actual,down,14,3735552)=={l:n for l,(_,n) in enumerate(down)}
        calls=[v for v in hist[h][1] if s<=v[1]<e];up={v[0]:v for v in hist[h][2] if s<=v[1]<e}
        table={c[0]:c[3] for c in calls};assert len(calls)==len(up)==len(table)==160
        g=placement(table,table,1024<<20);host=placement([n for n in table if n not in g],table,384<<20)
        assert len(g)==87 and len(host)==29
        def proofs(trace):return {(r,k):b for tag,r,k,a,b in trace if tag=='verify'}
        p0,p1=proofs(t0[i]),proofs(t1[i]);assert len(p0)==len(p1)==1120
        spans=[];records=[]
        for l,name in enumerate(names):
            idx,=([i for i,c in enumerate(calls) if c[0]==name])
            _,x,off,n,ds,de,hs,he,y=calls[idx];_,us,ue,nb=up[name]
            assert (off,n)==tuple(down[l]) and n==nb and s<=us<=x<=ds<de<=hs<he<=y<=ue<=e
            assert idx and actual.count(['common',off,n])==1
            assert up[calls[idx-1][0]][2]<=p0[112*l,0]<p0[112*l+104,1]<=x
            assert idx+1==len(calls) or ue<=calls[idx+1][1]
            copies=[(a,b,z) for a,b,z in gpu if a<ue and y<b]
            owned=bool(copies) and all(y<=a<b<=ue for a,b,z in copies) and sum(z for a,b,z in copies)==n
            a,b=p1[l*112,0],p1[l*112+104,1];assert cs<=a<b<=ce
            spans.append((l,y-x,a,b,owned))
            records.append([l,'gpu' if name in g else 'host' if name in host else 'transient',n,y-x,b-a,owned])
        seconds=parent['cells']['early.0']['data'][str(row)][0]
        result=cost(spans,seconds*1e9,ext['comparison']['p95_pct']>0)
        rows.append(dict(row=row,classes=records,**result))
    return dict(parent=H(root/'report.json'),external=H(root/'external/report.json'),witness=parent['witness'],
                old=PROFILE,rows=rows,qualifies=all(v['qualifies'] for v in rows))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(screen(Path.cwd()),sort_keys=True,allow_nan=False))
