"""One real unsplit Mistral graph: change the source of four weights, not its matmuls."""
from contextlib import ExitStack
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import sys
from unittest.mock import patch

import measure_elastic_host as g
from harpq.integrity import sha256_file as H
from anchor_exact_source import ExactSource,INDEX,SOURCE,register
from anchor_feedback import Feedback
from joint_anchor import LAYERS,WIRE,PAID,bill,matched

PINS=('691cdfa1ce421d91cfe516b260b9abd9b96f9b94130fdafbcc8fa7f3966575c8',
      '080b68bae60dc69c1eb32ac702287b7bf9e9fdf079c87d19c61b4f2f06bfba0a',
      '7474f05d43c18e3a05c5aac97ef5cc2fbd477523fcfe979dfd2d937d9ba42a5b',
      '917897b20d29fd3efb683b62eca0a0130eb8d4d28c0ce125eb3e559d191f3558')


def materials():
    orig=Path(os.environ['PAID_ROOT']);layers=Path(os.environ['LAYER_ROOT'])
    data=(layers/'build.json').read_bytes()
    assert sha256(data).hexdigest()=='13fb3f10539d1ca177be4657622d56a13fa69e4a11cba6d1635b77944e00ac60'
    plan={r['layer']:(layers/f"layer.{r['layer']}",r['index'],r['raw']) for r in json.loads(data)['records']}
    plan[16]=(orig,INDEX,SOURCE);assert set(plan)==set(LAYERS)
    return plan


def run(row,arm):
    assert arm in ('stock','joint','matched') and row in range(4)
    framed=arm=='joint';equal=arm=='matched';plan=materials();names={f'model.layers.{i}.mlp.down_proj':i for i in LAYERS}
    p=Path(os.environ['FRAMED_REF'])/f'row.{row}/stock/steps.jsonl'
    assert H(p)==PINS[row];prior=[json.loads(l) for l in p.read_text().splitlines()]
    t=g.graph.t;original=g.packed.sources;history=g.packed.history;init=g.graph.HostProjections.__init__;binding=[];loans=[]
    def sources():
        opened,allowed=original();assert len(allowed)==3 and not binding
        if framed or equal:
            for path,_,_ in plan.values():register(allowed,path)
        binding.append((opened,allowed));return opened,allowed
    def setup(obj,bank,e,inventory):
        init(obj,bank,e,inventory);t.cuda.synchronize()
        bank.buf=g.renew(bank.buf,48168960,os.sysconf('SC_PAGE_SIZE'))
        if equal:
            from matched_anchor_source import Matched
            assert not attached
            attached.append(Matched(outer,obj,plan,names,Path(os.environ['PAID_ROOT'])/'rans.so'))
    class Done(Exception):pass
    def collect(e,b,net,st,order,ids,first,**kw):
        assert first['row']==4 and first['warm'] and not b.cache.values and not b.ram.values
        assert not t.backends.cuda.matmul.allow_tf32 and not t.is_autocast_enabled()
        assert all(n in b.all and b.b.extents[b.b.spec[n][0]][1]==WIRE for n in names)
        tiers=['gpu' if n in b.plan else 'host' if n in b.ram.plan else 'transient' for n in names]
        assert not set(b.plan)&set(b.ram.plan)
        with ExitStack() as stack:
            log=stack.enter_context(open('steps.jsonl','x'));j=0;actual={};local={};ops=[];ten={}
            fb=Feedback(ids,row);bank=b.b
            if framed:
                buf=stack.enter_context(mmap.mmap(-1,512<<10))
                readers={n:ExactSource(plan[i][0],'full',stack,index=plan[i][1],wire=plan[i][2],
                                       library=Path(os.environ['PAID_ROOT'])/'rans.so',buffer=buf) for n,i in names.items()}
                oldget=type(b).__getitem__;original_read=bank.read
                def guarded(n):
                    if n in names:raise RuntimeError('native target read escaped the framed path')
                    return original_read(n)
                def get(obj,n):
                    if n not in names:return oldget(obj,n)
                    assert obj is b and e.pending is None and n not in b.cache.values and n not in b.ram.values
                    wire,shape,heads=bank.spec[n];assert tuple(shape)==(4096,14336) and not heads and bank.rows[wire][3]=='Q4_K'
                    obj.names.append(n)
                    host,op=readers[n].fill(bank.buf)
                    device=t.from_numpy(host.reshape(-1)).cuda()
                    assert device.nbytes==WIRE and device.is_cuda and device.is_contiguous() and device.dtype==t.uint8
                    w=e.w[0].view(-1)[:4096*14336].view(4096,14336)
                    ops.append(dict(op,layer=names[n],h2d=device.nbytes))
                    return g.graph.expand(device,w,False,False)
                stack.enter_context(patch.object(bank,'read',guarded))
                stack.enter_context(patch.object(type(b),'__getitem__',get))
            def consumed(_,args,kw):
                x=kw['input_ids'];assert x.is_cuda
                raw=x.detach().cpu().numpy().reshape(-1)
                assert raw.tolist()==(ids[row,:16].tolist() if not j else [fb.predictions[-1]])
                actual['consumed']=sha256(raw.tobytes()).hexdigest()
            def project(i,args,y):
                x,=args;n=1 if j else 16
                assert x.is_cuda and y.is_cuda and x.shape==(1,n,14336) and y.shape==(1,n,4096) and i not in local
                local[i]=[sha256(z.detach().contiguous().cpu().numpy()).hexdigest() for z in (x,y)];ten[i]=y
            def onward(i,y):assert y is ten.pop(i)
            for i in LAYERS:
                mod=net.model.layers[i].mlp
                stack.enter_context(mod.down_proj.register_forward_hook(lambda _,args,y,i=i:project(i,args,y)))
                stack.enter_context(mod.register_forward_hook(lambda _,args,y,i=i:onward(i,y)))
            stack.enter_context(net.register_forward_pre_hook(consumed,with_kwargs=True))
            def feedback(_,args,y):actual['feedback']=list(fb.step(j,int(y.logits[0,-1].argmax().item())))
            stack.enter_context(net.register_forward_hook(feedback))
            def verify(r,step,ref):
                nonlocal j
                ctrl=prior[j];assert step==j and ref is None and r['hashes']==ctrl['hashes']
                assert actual['consumed']==ctrl['consumed_hash'] and actual['feedback']==ctrl['feedback']
                assert list(local)==list(LAYERS) and not ten and local[16]==[ctrl['input'],ctrl['output']]
                a=bill(tiers,j,framed)
                if equal:
                    a=matched(tiers,j)
                    m=attached[0].capture(b,names,plan,tiers)
                    assert [o['layer'] for o in m['reads']]==a['reads'] and m['copies']==[[i,WIRE] for i in a['copies']]
                    actual['matched']=m
                g._verify(r,j,ctrl['hashes'],*a['common'])
                assert r['projection_h2d']==a['h2d'] and [r['packed_cache'],r['entries']]==a['gpu']
                assert [r['ram_bytes'],r['ram_entries']]==a['ram'] and r['ram_hits']==(a['ram'] if j else [0,0])
                assert r['pipeline']==['ahead',7471104,448,416]
                wanted=tuple(i for i in range(23,32) if not framed or i not in LAYERS) if j else ()
                assert len(loans)==j+1 and loans[j]==(j,wanted)
                assert [op['layer'] for op in ops]==(list(LAYERS) if framed else [])
                for op in ops:
                    assert op['call']==j and op['wire']==plan[op['layer']][2] and op['read']==PAID and op['ops']==129
                    assert op['retained']==op['hits']==op['hit_bytes']==0 and op['cap']==30<<20 and op['h2d']==WIRE
                print(json.dumps(dict(j=j,**actual,local=local,ops=ops,hashes=r['hashes'],tiers=tiers,common=r['common'],
                                      gates=r['gates'],loans=wanted,h2d=r['projection_h2d'],gpu=a['gpu'],ram=a['ram']),sort_keys=True),file=log,flush=True)
                j+=1;local.clear();ops.clear();actual.clear()
            request=dict(row=row,warm=True)
            result=history(e,b,net,st,order,fb.ids,request,**dict(kw,verify=verify))
            assert len(result['steps'])==j==9 and (not framed or all(r.call==9 for r in readers.values()))
            guests=[]
            for pos,s in enumerate(result['steps']):
                target=matched(tiers,pos)['target_read'] if equal else bill(tiers,pos,framed)['target_read']
                lower=s['common'][0]+s['gates'][0]+target
                assert s['guest']>=lower;guests.append([s['guest'],lower])
            opened,allowed=binding[0];assert opened==allowed and len(opened)==(3 if arm=='stock' else 11)
            with open('receipt.json','x') as f:json.dump(dict(guests=guests,opened=sorted(map(str,opened)),tiers=tiers,
                host_scratch=len(bank.buf),device_scratch=e.w[0].nbytes,aligned_staging=(512<<10) if arm!='stock' else 0),f,sort_keys=True)
        raise Done
    def dispatch(block,mode,observe):
        return g.run_cold_loan.down.run(block,mode,observe,external=LAYERS if framed else (),
                                        on_epoch=lambda epoch,items:loans.append((epoch,items)))
    attached=[]
    with ExitStack() as outer,patch.object(g.graph.HostProjections,'__init__',setup),patch.object(g.packed,'history',collect),patch.object(g.packed,'sources',sources),patch.object(g.run_cold_loan.wave,'incumbent',dispatch):
        try:g.run_cold_loan.run(0,'base',False)
        except Done:return
    raise RuntimeError('worker never reached requested model')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require asserts')
    run(int(sys.argv[1]),sys.argv[2])
