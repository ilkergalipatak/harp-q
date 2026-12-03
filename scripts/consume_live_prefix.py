"""Replace only layer 16's down projection with a scheduled, authenticated v2 reader."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import measure_elastic_host as graph
from harpq.torch_projection import ProjectionSession
from prefix_projection import NAME,PREP,DEMAND,SCHEDULE,verify_io
from live_kv import client, receive


def run(mode):
    assert mode in ('oracle','native'); t=graph.graph.t
    d=Path(os.environ['PKG']); ctrl=Path(os.environ['CONTROL'])
    assert sha256((d/'prepare.json').read_bytes()).hexdigest()==PREP
    prep=json.loads((d/'prepare.json').read_bytes())
    assert sha256((ctrl/'projection.jsonl').read_bytes()).hexdigest()==prep['reference']
    control=[json.loads(l) for l in (ctrl/'projection.jsonl').read_text().splitlines()]
    canonical=json.loads((ctrl/'elastic.json').read_bytes())['steps']
    gold={}
    if mode=='oracle':
        for p in set(SCHEDULE):
            payload=(d/f'oracle.{p}.f32').read_bytes();assert sha256(payload).hexdigest()==prep['oracle'][p]
            gold[p]=np.frombuffer(payload,'<f4').reshape(24,4096)
    init=graph.graph.HostProjections.__init__;oldhist=graph.packed.history
    def setup(b,bank,e,names):
        init(b,bank,e,names)
        t.cuda.synchronize()
        bank.buf=graph.renew(bank.buf,48168960,os.sysconf('SC_PAGE_SIZE'))
    class Done(Exception):pass
    def history(e,b,net,st,order,ids,old,**kw):
        assert old['row']==4 and old['warm'] and NAME in b.ram.plan and NAME not in b.plan
        assert NAME in b.all and e.common is b
        b.all.remove(NAME)  # no fake common-bank read or visit for the substituted projection
        with ExitStack() as stack:
            stack.callback(b.all.add,NAME)
            session=stack.enter_context(ProjectionSession(os.environ['PROJ_LIB'],d/'weights',0,0,
                        reuse_stage_source=True,extent_reads=True,trusted_demand_sha256=DEMAND)) if mode=='native' else None
            log=stack.enter_context(open('local.jsonl','x'))
            observer=stack.enter_context(client(Path.cwd().name))
            forward=e.linear;j=0;pending={};steps=[]
            def linear(name,x,arm):
                if name!=NAME:return forward(name,x,arm)
                n=1 if j else 16;p=SCHEDULE[j]
                assert not pending and x.shape==(1,n,14336) and x.is_cuda and x.is_contiguous() and x.dtype==t.float32
                hx=sha256(x.detach().cpu().numpy().tobytes()).hexdigest();assert hx==control[j]['input']
                pos=15+j if j else 0
                ledgers=[]
                if session is None:
                    y=t.from_numpy(gold[p][pos:pos+n].copy()).to(x.device)
                else:
                    parts=[]
                    for v in x.view(n,14336).split(8):
                        cap=p*15728640
                        session.begin_read_limit(cap)
                        try:
                            val,r=(session.project(NAME,v[0],4096,p) if len(v)==1
                                   else session.project_rows(NAME,v,4096,p))
                        finally: used=session.end_read_limit()
                        verify_io(r,p); assert used==r['ssd_physical']
                        parts.append(val.view(-1,4096));ledgers.append(r)
                    y=parts[0] if len(parts)==1 else t.cat(parts,dim=0)
                y=y.reshape(1,n,4096)
                assert y.is_cuda and y.dtype==t.float32 and y.is_contiguous()
                raw=y.detach().cpu().numpy().tobytes()
                with open(f'{j}.y.f32','xb') as f:f.write(raw)
                pending.update(y=y,input=hx,output=sha256(raw).hexdigest(),p=p,io=ledgers)
                return y
            layer=net.model.layers[16]
            def mlp(_,args,y):assert y is pending.pop('y')
            def block(_,args,y):pending['hidden']=y[0] if isinstance(y,tuple) else y
            def consume(_,args,kwarg):
                actual=args[0] if args else kwarg['hidden_states']
                assert pending.pop('hidden') is actual and actual.is_cuda
                pending['next_same']=True
            def capture_kv(_,args,value):
                kv=value.past_key_values
                tensors=tuple(kv.key_cache)+tuple(kv.value_cache);assert len(tensors)==64
                for v in tensors:
                    assert v.is_cuda and v.dtype==t.float32 and v.shape==(1,8,16+j,128)
                    observer.sendall(memoryview(v.detach().contiguous().cpu().numpy()).cast('B'))
                if receive(observer,1)!=b'K':raise RuntimeError('missing KV observer acknowledgement')
            def verify(r,step,ref):
                nonlocal j
                assert j==step and old['steps'][j][11:13]==ref and ref==canonical[j]['hashes']
                assert pending['next_same'] and r['gates']==canonical[j]['gates']
                assert r['common']==([2038431744,159] if j==0 else [597491712,44])
                assert r['projection_h2d']==([2038431744,159] if j==0 else [964952064,72])
                assert r['ram_bytes']==367460352 and r['ram_entries']==28 and r['packed_cache']==1073479680
                assert r['ram_hits']==([0,0] if j==0 else [367460352,28]) and r['entries']==87
                assert r['pipeline']==['ahead',7471104,448,416] and r['kv_bytes']==64*8*(16+j)*128*4
                print(json.dumps(dict(j=j,**pending,common=r['common'],gates=r['gates'],h2d=r['projection_h2d'],
                                      hashes=r['hashes'],original_q4k=ref),sort_keys=True),file=log,flush=True)
                steps.append(j);pending.clear();j+=1
            stack.enter_context(patch.object(e,'linear',linear))
            stack.enter_context(layer.mlp.register_forward_hook(mlp))
            stack.enter_context(layer.register_forward_hook(block))
            stack.enter_context(net.model.layers[17].register_forward_pre_hook(consume,with_kwargs=True))
            stack.enter_context(net.register_forward_hook(capture_kv))
            rec=oldhist(e,b,net,st,order,ids,old,**dict(kw,verify=verify))
            assert len(rec['steps'])==j==len(steps)==9 and not pending
        raise Done
    with patch.object(graph.graph.HostProjections,'__init__',setup),patch.object(graph.packed,'history',history):
        try:graph.run_cold_loan.run(0,'base',False)
        except Done:return
    raise RuntimeError('warm-only request not completed')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run(sys.argv[1])
