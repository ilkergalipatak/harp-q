"""Read-only comparison: aligned prefill/decode deltas and the same nine prefill extents."""
import json
import os
from pathlib import Path
from audit_down_loan import H,load,jsonl,PROFILE
from forward_phases import split


def table(report,prefix):
    out={}
    for name,cell in report['cells'].items():
        if not name.startswith(prefix):continue
        for row,v in cell['data'].items():
            i=int(row)
            if i in out:raise ValueError('duplicate history')
            out[i]=v
    return out


def prefill(mp):
    assert H(mp/'down-profile.json')==PROFILE
    p=mp/'down.base';pins=load(mp/'down-profile.json')['pins']
    for n in ('addresses.jsonl','gpu.tsv','common.jsonl','temporal.jsonl'):assert H(p/n)==pins[n]
    a=jsonl(p/'addresses.jsonl');hist=jsonl(p/'common.jsonl');tr=jsonl(p/'temporal.jsonl')[9:]
    with (p/'gpu.tsv').open() as f:copies=[(int(x),int(y),int(n)) for x,y,n,k in (l.split() for l in f) if k=='h2d']
    out=[]
    for h in (0,1):
        row,j,s,e,reads,_=a[9*h];assert [row,j]==[40+h,0] and hist[h][0]==row
        calls=[v for v in hist[h][1] if s<=v[1]<e];up={v[0]:v for v in hist[h][2] if s<=v[1]<e}
        proofs={(r,k):y for tag,r,k,x,y in tr[9*h] if tag=='verify'}
        assert len(calls)==len(up)==160 and len(proofs)==1120
        bounds=[];duration=[];exact=0;sizes=[]
        for l in range(23,32):
            name=f'model.layers.{l}.mlp.down_proj'
            i,=([i for i,c in enumerate(calls) if c[0]==name])
            _,start,off,n,*_,stop=calls[i];_,us,ue,un=up[name]
            begin=proofs[112*l,0];last=proofs[(14*l+13)*8,1]
            assert i and up[calls[i-1][0]][2]<=begin<last<=start<stop and us<=start<stop<=ue
            assert un==n and reads.count(['common',off,n])==1 and (i+1==len(calls) or ue<=calls[i+1][1])
            dma=[(x,y,z) for x,y,z in copies if x<ue and y>stop]
            exact+=int(bool(dma) and all(stop<=x<y<=ue for x,y,_ in dma) and sum(z for _,_,z in dma)==n)
            bounds.append(min(last-begin,stop-start));duration.append(stop-start);sizes.append(n)
        assert sum(sizes)==388104192
        out.append(dict(row=row,exact_dma=exact,bytes=sum(sizes),service_ms=sum(duration)/1e6,
                        fixed_trace_cover_ms=sum(bounds)/1e6))
    return out


def analyze(root):
    r=load(root/'report.json')
    out=dict(internal=split(table(r,'early.'),table(r,'base.')),parent=H(root/'report.json'))
    if all(c['pass'] for c in r['comparisons'].values()):
        e=load(root/'external/report.json');assert e['parent']==out['parent']
        out.update(external=split(table(e,'a'),table(e,'q')),external_pin=H(root/'external/report.json'))
        if not e['comparison']['pass']:out['prefill_screen']=prefill(Path(os.environ['MP']))
    return out


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps(analyze(Path.cwd()),sort_keys=True,allow_nan=False))
