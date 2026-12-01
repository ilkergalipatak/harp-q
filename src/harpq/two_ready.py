"""Prompt-only two-request admission. Targets and future IDs never enter the wire."""
import json


def encode_pair(prompts):
    if (len(prompts)!=2 or prompts[0]==prompts[1] or
            any(not isinstance(v,list) or len(v)!=16 or any(type(i)!=int or not 0<=i<32000 for i in v)
                for v in prompts)):raise ValueError('two distinct 16-ID prompts required')
    return json.dumps(prompts,separators=(',',':'))


def decode_pair(data):
    rows=json.loads(data)
    if not isinstance(rows,list) or encode_pair(rows)!=data:raise ValueError('noncanonical pair')
    return rows


class Lanes:
    def __init__(self,prompts,*,horizon=16):
        if horizon not in (4,16):raise ValueError('unregistered service horizon')
        self.horizon=horizon
        self.prompts=decode_pair(encode_pair(prompts));self.tokens=[[],[]]

    def next(self,policy):
        if policy not in ('serial','paired'):raise ValueError('unknown service policy')
        ready=[(i,t[-1:] if t else self.prompts[i]) for i,t in enumerate(self.tokens)
               if len(t)<self.horizon and t[-1:]!=[2]]
        return ready[:1] if policy=='serial' else ready

    def accept(self,i,token):
        if (type(i)!=int or i not in (0,1) or type(token)!=int or not 0<=token<32000 or
                len(self.tokens[i])>=self.horizon or self.tokens[i][-1:]==[2]):raise ValueError('invalid live emission')
        self.tokens[i].append(token)


def schedule(clock):
    return [(g,policy,j>=2 if clock else g==4) for g in (2,4)
            for j,policy in enumerate((('serial','paired','paired','serial') if g==2 else
                                      ('paired','serial','serial','paired'))[:4 if clock else 2])]


def event_clock(request,events,policy,launch,*,horizon=16):
    m=Lanes(decode_pair(request),horizon=horizon);arrivals=[[],[]];pos=0;sends=recvs=launch
    def take(kind):
        nonlocal pos,sends,recvs
        if pos>=len(events):raise ValueError('short event stream')
        line,at=events[pos];pos+=1;fields=line.split()
        if not fields or fields[0]!=kind:raise ValueError('wrong event type')
        vals=list(map(int,fields[1:]))
        if not vals or not sends<=vals[-1]<=at or recvs>at:raise ValueError('invalid timestamps')
        sends=vals[-1];recvs=at
        return vals[:-1],at
    fields,ready=take('READY')
    if fields:raise ValueError('wrong READY')
    while active:=m.next(policy):
        for lane,_ in active:
            fields,at=take('TOKEN')
            if len(fields)!=3 or fields[:2]!=[lane,len(m.tokens[lane])]:raise ValueError('wrong lane/step')
            m.accept(lane,fields[2]);arrivals[lane].append(at)
    span=max(x[-1] for x in arrivals)-ready
    if len(events)!=pos or span<=0:raise ValueError('trailing stream or empty makespan')
    return dict(tokens=m.tokens,makespan_ns=span,ttft_ns=[v[0]-ready for v in arrivals],
                completion_ns=[v[-1]-ready for v in arrivals],itl_ns=[[b-a for a,b in zip(v,v[1:])] for v in arrivals])


def require_systems_history(r):
    keys=('wiki','play')
    periods=r.get('periods',{})
    tags={s+k for s in ('g4-oracle-','g2-physical-','g4-physical-') for k in keys}
    if (r.get('passed') is not True or r.get('systems_replication')!={'wiki':1,'play':2}
            or r.get('physical_exact')!={k:True for k in keys} or set(periods)!=tags):
        raise ValueError('need the exact six-scope systems cohort')
    for key in keys:
        oracle=periods['g4-oracle-'+key]
        for role in ('g4-oracle-','g2-physical-','g4-physical-'):
            row=periods[role+key]
            if (row['positions']!=31 or len(row['tokens'])!=16 or row['tokens']!=oracle['tokens']
                    or 2 in row['tokens'][:-1] or row['stop']!=('eos' if row['tokens'][-1]==2 else 'horizon')):
                raise ValueError('the matched 16-emission service cohort did not qualify')
            if role!='g4-oracle-':
                proof=row['strict_common']
                if not (row['full_pass'] and proof['passed'] and proof['rank_differences']==0):
                    raise ValueError('page ordering or numerical qualification failed')


def pair_reference(root,systems_pin=None):
    from .lazy_experts import bound_bytes
    from .micro_generation import load_systems_pair,registered_prompt
    paths=[root/'panels/ids.npy',root/'second-source-score-v1/panels/ids.npy']
    if systems_pin is None:
        pin='749f7c255d253e6c6af7070c9b77b224572849f5fe8ac41153ad73a22447b349'
        d=root/'free16-v1'
        ref=json.loads(bound_bytes(d/'verified.json',pin,1<<20))
        if ref['passed'] is not True:raise ValueError('unqualified original isolated cohort')
        prompts={k:registered_prompt(path,k) for k,path in zip(('wiki','play'),paths,strict=True)}
    else:
        pin=systems_pin
        d=root/'free16-systems-v1'
        ref=json.loads(bound_bytes(d/'ordered/verified.json',pin,1<<20))
        require_systems_history(ref)
        prompts=load_systems_pair(*paths)
    return d,ref,prompts,pin


def require_qualification(r,*,prior=None):
    tags={f'g{g}-p{j}-{a}' for j,(g,a,_) in enumerate(schedule(False))}
    if ((prior is not None and r.get('prior')!=prior) or r.get('clock') is not False
            or r.get('passed') is not True or set(r.get('periods',{}))!=tags or
            any(v.get('exact')!=[True,True] or v.get('tokens')!=32 for v in r['periods'].values())):
        raise ValueError('four bit-exact two-request scopes required')


def mandatory_tables(cold,gpu,ram):
    from fractions import Fraction
    tiers={}
    for tier,room in [('gpu',gpu),('ram',ram)]:
        for n,d,f,h in sorted(cold,key=lambda v:(-Fraction(v[2],v[3]),v[0])):
            if n not in tiers and h<=room:tiers[n]=tier;room-=h
    sources=[tiers.get(n,'disk') for n,_,_,_ in cold]
    return [[n,d,f if t=='disk' else 0,h if t!='gpu' else 0]
            for (n,d,f,h),t in zip(cold,sources,strict=True)],sources


def per_lane(x,fn,join):
    if len(x)==1:return fn(x)
    if len(x)!=2:raise ValueError('one or two ready lanes required')
    return join([fn(x[i:i+1]) for i in range(2)])
