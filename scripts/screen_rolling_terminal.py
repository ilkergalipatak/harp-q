"""Price reordering two independent row groups without reading a residual before its parents."""
import importlib.util
import json
import os
from pathlib import Path
from audit_down_loan import H,load,jsonl
from rolling_terminal import cover

SOURCES={'expand_gpu':'c654d61dc8d494bd3e257b1e3547b330817d18a730b0ead784be37b008c87608',
         'one_gpu':'8cac15f9093287d3dd2593a39803bc42a7c1d2e459de8fa6886284e12c853bd1',
         'first_banks':'659a606c8cec5083b6c935b784a23e2c10f43e98bed92263a2e51d7adc705c80',
         'one_tail':'97641cce6fad0d71113a09597d8b51b48973036b596f81f64d365ef1de4c0f9a',
         'paired_io':'3104372f6af34480a69070c7707f5f0b78fd56bc74fcb2eeb4565c3e52d8ecd0'}


def screen(root,parent):
    for mod,sha in SOURCES.items():assert H(Path(importlib.util.find_spec(mod).origin))==sha
    q=load(root/'profile.json');ex=load(root/'exchange.json');assert q['qualified'] and not ex['qualifies']
    assert ex['profile']==H(root/'profile.json') and H(parent/'report.json')==q['parent']
    p=root/'profile'
    for n in ('terminal.jsonl','temporal.jsonl'):assert H(p/n)==q['pins'][n]
    rows=jsonl(p/'terminal.jsonl');trace=jsonl(p/'temporal.jsonl')[9:]
    clocks=load(parent/'report.json')['cells']['early.0']['data']
    # 8192 programs x 1024 elements, alternating 524288-element stripes
    # between gate/up. Fourteen contiguous, non-overlapping ranges in each.
    stride=14336*4096;chunk=8*524288
    assert stride==14*chunk and 8192*1024==2*chunk and chunk==8*128*4096
    results=[]
    for h,(row,_,recs) in enumerate(rows):
        assert row==40+h;steps=[]
        for j in range(9):
            tr={(r,k):(a,b) for tag,r,k,a,b in trace[9*h+j] if tag=='verify'}
            costs=[];prev=0
            for v in recs[448*j:448*(j+1)]:
                r=v['row'];a,b=tr[r,0];c,d=tr[r,1];launch,returned=v['launch']
                assert prev<=a<b<=c<d<=launch<=returned;prev=returned
                terminal=0
                if v['state'] in ('stream','fill'):
                    x,y,_,_=v['disk'];u,w=tr[r,2]
                    assert d<=x<y<=u<w<=launch
                    terminal=(y-x)+(w-u)
                costs.append((r,terminal,(b-a)+(d-c)))
            count,ns=cover(costs,32,14)
            assert count==(0 if j in (4,5,6) else 208)
            steps.append([j,count,ns/1e6])
        possible=sum(s[2] for s in steps);threshold=50*clocks[str(row)][0]
        results.append(dict(row=row,steps=steps,fixed_service_ms=possible,five_pct_ms=threshold,
                            screen_pass=possible>threshold))
    assert len(results)==2
    return dict(profile=ex['profile'],exchange=H(root/'exchange.json'),sources=SOURCES,
                held_extra_parent_payload_B=3735552,rows=results,qualifies=all(x['screen_pass'] for x in results))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('screen requires assertions')
    print(json.dumps(screen(Path.cwd(),Path(os.environ['DL'])),sort_keys=True))
