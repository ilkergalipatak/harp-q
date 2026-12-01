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
    def __init__(self,prompts):
        self.prompts=decode_pair(encode_pair(prompts));self.tokens=[[],[]]

    def next(self,policy):
        if policy not in ('serial','paired'):raise ValueError('unknown service policy')
        ready=[(i,t[-1:] if t else self.prompts[i]) for i,t in enumerate(self.tokens)
               if len(t)<16 and t[-1:]!=[2]]
        return ready[:1] if policy=='serial' else ready

    def accept(self,i,token):
        if (type(i)!=int or i not in (0,1) or type(token)!=int or not 0<=token<32000 or
                len(self.tokens[i])>=16 or self.tokens[i][-1:]==[2]):raise ValueError('invalid live emission')
        self.tokens[i].append(token)


def schedule(clock):
    return [(g,policy,j>=2 if clock else g==4) for g in (2,4)
            for j,policy in enumerate((('serial','paired','paired','serial') if g==2 else
                                      ('paired','serial','serial','paired'))[:4 if clock else 2])]


def event_clock(request,events,policy,launch):
    m=Lanes(decode_pair(request));arrivals=[[],[]];pos=0;sends=recvs=launch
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


def require_qualification(r):
    tags={f'g{g}-p{j}-{a}' for j,(g,a,_) in enumerate(schedule(False))}
    if (r.get('clock') is not False or r.get('passed') is not True or set(r.get('periods',{}))!=tags or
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
