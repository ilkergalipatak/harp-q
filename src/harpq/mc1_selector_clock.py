"""Fixed midpoint service cases. Times are parent observations, not CUDA-event clocks."""
from .anchor_wire import score_events


def schedule():
    first=[]
    for j,(g,key) in enumerate(((2,'wiki'),(4,'play'),(4,'wiki'),(2,'play'))):
        arms=('fixed-retain','dynamic-retain')
        first.extend((g,key,a) for a in (arms[::-1] if j%2 else arms))
    return [(f'g{g}-c{i:02}-{key}',g,key,a) for i,(g,key,a) in enumerate(first+first[::-1])]


def times(launch,events,request):
    v=score_events(launch,events,request,'own');ready=events[0][1]
    return dict(ttft_ns=events[1][1]-ready,completion_ns=events[-1][1]-ready,
                decode_ns=v['decode_ns'],launch_to_ready_ns=ready-launch)


def summarize(rows):
    from statistics import mean
    jobs=schedule()
    if set(rows)!={tag for tag,*_ in jobs}:raise ValueError('missing or unexpected clock period')
    result={}
    for g in (2,4):
        cells=result[str(g)]={}
        for name in ('ttft','completion','mean_decode'):
            pairs=[]
            for i in range(0,len(jobs),2):
                (a,ga,ka,pa),(b,gb,kb,pb)=jobs[i:i+2]
                if ga!=g:continue
                if ga!=gb or ka!=kb or pa==pb:raise ValueError('not matched by cap and prompt')
                x,y=(rows[t] for t in ((a,b) if pa=='fixed-retain' else (b,a)))
                if name=='mean_decode':
                    if not x['decode_ns'] or not y['decode_ns']:continue
                    pairs.append((mean(x['decode_ns']),mean(y['decode_ns'])))
                else:pairs.append((x[name+'_ns'],y[name+'_ns']))
            if not pairs:cells[name]=None;continue
            f,d=[mean(v) for v in zip(*pairs,strict=True)]
            cells[name]=dict(fixed_ms=f/1e6,dynamic_ms=d/1e6,fixed_pct=100*(f/d-1),
                             matched_fixed_wins=sum(x<y for x,y in pairs),pairs=len(pairs))
    return result
