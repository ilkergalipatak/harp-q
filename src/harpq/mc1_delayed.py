"""Two physical stdin writes. Lane 1 is unknown to the model until lane 0 emits twice."""
from hashlib import sha256
import json
import subprocess
import time

from .two_ready import Lanes,decode_pair,encode_pair

SCREEN='880cc348e0aa0c62c04517dbcd51dfd2668cbacd3d534f00a9cf37ef62c2d603'


def frame(i,ids):
    if (i not in (0,1) or not isinstance(ids,list) or len(ids)!=16
            or any(type(x)!=int or not 0<=x<32000 for x in ids)):
        raise ValueError('expected one registered lane and 16 prompt IDs')
    return f'{i}:'+json.dumps(ids,separators=(',',':'))+'\n'


def receive(stream,i):
    line=stream.readline(256)
    if not line.startswith(f'{i}:'):raise ValueError('missing or misordered prompt frame')
    ids=json.loads(line[2:])
    if line!=frame(i,ids):raise ValueError('noncanonical prompt frame')
    return ids


def ack(i,ids):
    return f'ACK {i} '+sha256(frame(i,ids).encode('ascii')).hexdigest()


class LateLanes(Lanes):
    def __init__(self,first):
        frame(0,first);self.prompts=[first.copy(),None];self.tokens=[[],[]];self.horizon=4

    def admit(self,second):
        if self.prompts[1] is not None or len(self.tokens[0])!=2 or self.tokens[1]:
            raise ValueError('second prompt must arrive at the registered token boundary')
        encode_pair([self.prompts[0],second]);self.prompts[1]=second.copy()

    def next(self,policy):
        ready=super().next(policy)
        if self.prompts[1] is None:
            if len(self.tokens[0])>=2 or self.tokens[0][-1:]==[2]:raise ValueError('missing release or early EOS')
            return ready[:1]
        if policy=='paired' and len(ready)==2:
            lo=min(map(len,self.tokens));return [(i,a) for i,a in ready if len(self.tokens[i])==lo]
        return ready


def verify(raw,wire,policy,*,mixed=False):
    """Check both actual writes, model acknowledgements, and every live output in order."""
    prompts=decode_pair(wire)
    if mixed:
        from .mc1_mixed_position import MixedPosition
        m=MixedPosition(prompts[0])
    else:m=LateLanes(prompts[0])
    writes=raw['writes'];events=iter(raw['events'])
    if raw['request']!=wire or raw['rc']!=0 or len(writes)!=2:raise ValueError('unfinished exchange')
    child=parent=raw['launch']
    def take():
        nonlocal child,parent
        line,rx=next(events,('',0));label,_,stamp=line.rpartition(' ')
        if not stamp.isdigit() or not child<=int(stamp)<=rx or parent>rx:raise ValueError('invalid event or timestamp')
        child,parent=int(stamp),rx
        return label
    def check_ack(i):
        f,start,end=writes[i]
        if f!=frame(i,prompts[i]) or not parent<=start<=end:raise ValueError('premature or wrong prompt write')
        if take()!=ack(i,prompts[i]) or child<start or parent<end:raise ValueError('unbound prompt acknowledgment')
    check_ack(0)
    if take()!='READY':raise ValueError('missing READY')
    while active:=m.next(policy):
        for i,_ in active:
            fields=take().split()
            if len(fields)!=4 or fields[:3]!=['TOKEN',str(i),str(len(m.tokens[i]))]:raise ValueError('wrong live lane/step')
            m.accept(i,int(fields[-1]))
        if m.prompts[1] is None and len(m.tokens[0])==2:
            check_ack(1);m.admit(prompts[1])
    if next(events,None) is not None or list(map(len,m.tokens))!=[4,4]:raise ValueError('wrong horizon')
    return dict(tokens=m.tokens,release_after=2,**({'mixed':True} if mixed else {}))


def observe(argv,wire,policy,*,mixed=False):
    prompts=decode_pair(wire);raw=dict(request=wire,launch=time.monotonic_ns(),writes=[],events=[])
    with subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        def send(i):
            data=frame(i,prompts[i]);start=time.monotonic_ns()
            p.stdin.write(data.encode('ascii'));p.stdin.flush()
            raw['writes'].append([data,start,time.monotonic_ns()])
        try:
            send(0)
            while line:=p.stdout.readline(257):
                rx=time.monotonic_ns()
                if not line.endswith(b'\n') or len(line)>256 or len(raw['events'])>=11:
                    raise ValueError('invalid delayed stream framing')
                msg=line[:-1].decode('ascii');raw['events'].append([msg,rx]);j=len(raw['events'])
                if j<=4:
                    fields=msg.split();prefix=(ack(0,prompts[0]).split(),['READY'],['TOKEN','0','0'],['TOKEN','0','1'])[j-1]
                    if (fields[:len(prefix)]!=prefix or len(fields)!=len(prefix)+(1 if j<=2 else 2)
                            or not fields[-1].isdigit() or j>2 and not 0<=int(fields[-2])<32000):
                        raise ValueError('invalid release trigger')
                if j==4:send(1);p.stdin.close()
            raw['rc']=p.wait()
        except BaseException:
            p.kill();raise
    if not raw['rc']:raw['scores']=verify(raw,wire,policy,mixed=mixed)
    return raw


def compare_bills(serial,paired,offsets):
    from .down_generation import reuse_result
    verdict=reuse_result(serial,paired,delayed=True)
    match=all(dict(file_h2d=v['file_h2d'],traversals=v['traversals'])==offsets[k]
              for v,k in ((serial,4),(paired,2)))
    return dict(verdict,advance=verdict['advance'] and match,matched_forecast=match)
