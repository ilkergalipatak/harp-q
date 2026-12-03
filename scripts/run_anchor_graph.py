"""Only the live layer-16 down projection is replaced; all activations and KV remain on GPU."""
import ctypes as C
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import measure_elastic_host as g
from harpq.integrity import sha256_file as H
from anchor_source import Source,RAM
from anchor_graph import register_anchor_paths
from observe_anchor_kv import connection
from live_kv import receive


NAME='model.layers.16.mlp.down_proj'
GPU_IMAGE='ac849410e95517dd0197bf80335bd03d63693b0d339ff7041d45a84af1d0157b'


class Device:
    def __init__(self,root,stack):
        pins={p:h for h,p in (s.split() for s in (root/'deploy.sha256').read_text().splitlines())}
        assert H(root/'live.so')==pins['live.so']
        self.lib=C.CDLL(str(root/'live.so'));self.handles={}
        self.lib.hq_open_projection.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
        self.lib.hq_submit_projection.argtypes=[C.c_void_p]*7+[C.c_int]
        self.lib.hq_close_projection.argtypes=[C.c_void_p]
        for full,path,h in ((False,root/'mid.cubin',pins['mid.cubin']),(True,Path(os.environ['STOCKC']),GPU_IMAGE)):
            image=path.read_bytes();assert sha256(image).hexdigest()==h
            s=C.c_void_p();assert self.lib.hq_open_projection(C.byref(s),C.c_char_p(image))==0
            self.handles[full]=s;stack.callback(self.close,s)
    def close(self,s):
        g.graph.t.cuda.synchronize();assert self.lib.hq_close_projection(s)==0
    def submit(self,full,p,w,x,y):
        t=g.graph.t
        assert p.is_cuda and w.is_cuda and x.is_cuda and y.is_cuda
        assert x.is_contiguous() and x.shape[-2] in (1,8)
        rc=self.lib.hq_submit_projection(self.handles[full],t.cuda.current_blas_handle(),t.cuda.current_stream().cuda_stream,
                p.data_ptr(),w.data_ptr(),x.data_ptr(),y.data_ptr(),x.shape[-2])
        if rc:raise RuntimeError(f'CUDA submission failed ({rc})')


def run(row,arm,*,greedy=False,exact_cold=False):
    assert row in range(4) and arm in ('stock','full','partial','warm')
    root=Path(os.environ['FX']);panel=Path(os.environ['PANEL'])
    assert H(panel/'report.json')=='0f7f8bf0828323988ab4cf22a3bbf7ded35783c04004aecae7429474fffdee78'
    record=json.loads((panel/'report.json').read_bytes())['records'][row]
    d=panel/f'row.{row}';assert record['row']==row and H(d/'panel.json')==record['panel']
    ctrl=json.loads((d/'panel.json').read_bytes())['steps']
    framed=None
    if exact_cold:
        from anchor_exact_source import ExactSource,GREEDY_PINS,register
        assert greedy and arm=='full'
        p=Path(os.environ['FRAMED_REF'])/f'row.{row}/full/steps.jsonl'
        assert H(p)==GREEDY_PINS[row]
        framed=[json.loads(s) for s in p.read_text().splitlines()];assert len(framed)==9
    f=Path(os.environ['F'])/'constant';audit=f/'audit.json';assert H(audit)==g.packed.CONST
    arc=f/f'{row//2}.paired.json';assert H(arc)==json.loads(audit.read_bytes())['receipts'][arc.name]
    old,=[r for r in json.loads(arc.read_bytes())['rows'] if r['row']==row and not r['warm']]
    init=g.graph.HostProjections.__init__;history=g.packed.history;t=g.graph.t
    original_sources=g.packed.sources;binding=[]
    def sources():
        opened,allowed=original_sources()  # keep the installed exact-path audit hook active
        assert not binding and len(allowed)==3
        if exact_cold:register(allowed,Path(os.environ['PAID_ROOT']))
        elif arm!='stock':register_anchor_paths(allowed,Path(os.environ['ANCHOR']))
        binding.append((opened,allowed));return opened,allowed
    def setup(b,bank,e,names):
        init(b,bank,e,names);t.cuda.synchronize()
        bank.buf=g.renew(bank.buf,48168960,os.sysconf('SC_PAGE_SIZE'))
    class Complete(Exception):pass
    def collect(e,b,net,st,order,ids,first,**kw):
        assert first['warm'] and first['row']==4 and not b.ram.values and not b.cache.values
        assert NAME in b.all and NAME not in b.plan and b.ram.plan[NAME]==33030144
        with ExitStack() as stack:
            observer=None if exact_cold else stack.enter_context(connection(arm))
            logs=stack.enter_context(open('steps.jsonl','x'))
            layer=net.model.layers[16];pending={};j=0
            feedback=None
            if greedy:
                from anchor_feedback import Feedback
                feedback=Feedback(ids,row)
                def actual_ids(_,args,kwarg):
                    current=kwarg['input_ids'];assert current.is_cuda
                    observed=current.detach().cpu().numpy().reshape(-1)
                    expected=ids[row,:16] if not j else [feedback.predictions[-1]]
                    assert observed.tolist()==list(expected)
                    pending['consumed_hash']=sha256(observed.tobytes()).hexdigest()
                stack.enter_context(net.register_forward_pre_hook(actual_ids,with_kwargs=True))
            if arm!='stock':
                b.all.remove(NAME);old_slot=b.ram.plan.pop(NAME)
                assert sum(b.ram.plan.values())==367460352 and sum(b.ram.plan.values())+RAM<=400490496
                stack.callback(b.all.add,NAME);stack.callback(b.ram.plan.__setitem__,NAME,old_slot)
                src=(ExactSource(Path(os.environ['PAID_ROOT']),arm,stack) if exact_cold
                     else Source(Path(os.environ['ANCHOR']),arm,stack))
                device=Device(root,stack)
                forward=e.linear
                def linear(name,x,which):
                    if name!=NAME:return forward(name,x,which)
                    assert e.pending is None and not t.backends.cuda.matmul.allow_tf32 and not t.is_autocast_enabled()
                    w=e.w[0].view(-1)[:4096*14336].view(4096,14336);parts=[];ops=[]
                    for v in x.view(-1,14336).split(8):
                        host,op=src.fill(b.b.buf)
                        packed=t.from_numpy(host.reshape(-1)).cuda()  # synchronous copy; no host scratch alias on device
                        op['weight_h2d']=packed.nbytes
                        assert packed.nbytes==33030144 and packed.is_contiguous() and packed.dtype==t.uint8
                        y=t.empty((len(v),4096),dtype=t.float32,device=v.device)
                        device.submit(op['full'],packed,w,v,y);parts.append(y);ops.append(op)
                        del packed,host
                    pending['ops']=ops
                    return (t.cat(parts) if len(parts)>1 else parts[0]).view(1,-1,4096)
                stack.enter_context(patch.object(e,'linear',linear))
            def projection(_,args,y):
                x,=args; n=1 if j else 16
                assert x.is_cuda and x.is_contiguous() and x.shape==(1,n,14336)
                assert y.is_cuda and y.is_contiguous() and y.shape==(1,n,4096)
                sig=sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
                if not greedy or j==0:assert sig==ctrl[j]['input']
                raw=y.detach().cpu().numpy().tobytes()
                with open(f'{j}.y.f32','xb') as ff:ff.write(raw)
                pending.update(input=sig,output=sha256(raw).hexdigest(),y=y)
            def mlp(_,args,y):assert y is pending.pop('y')
            def block(_,args,y):pending['block']=y[0] if isinstance(y,tuple) else y
            def onward(_,args,kwarg):
                assert (args[0] if args else kwarg['hidden_states']) is pending.pop('block')
                pending['next_same']=True
            def kv(_,args,value):
                if feedback is not None:
                    pred=int(value.logits[0,-1].argmax().item())
                    pending['feedback']=feedback.step(j,pred)
                cache=value.past_key_values
                tensors=tuple(cache.key_cache)+tuple(cache.value_cache);assert len(tensors)==64
                for val in tensors:
                    assert val.is_cuda and val.dtype==t.float32 and val.shape==(1,8,16+j,128)
                    if observer is not None:observer.sendall(memoryview(val.detach().contiguous().cpu().numpy()).cast('B'))
                if observer is not None:assert receive(observer,1)==b'K'
            def verify(r,step,ref):
                nonlocal j
                assert j==step and pending['next_same']
                if greedy:assert ref is None and len(feedback.predictions)==j+1
                else:assert ref==ctrl[j]['hashes']
                if arm=='stock':
                    oracle=ctrl[j]['hashes'] if not greedy or j==0 else r['hashes']
                    g.host.validate_host_step(r,j,oracle)
                    if not greedy or j==0:assert pending['output']==ctrl[j]['output']
                else:
                    g._verify(r,j,r['hashes'],597491712 if j else 2038431744,44 if j else 159)
                    assert r['projection_h2d']==([964952064,72] if j else [2038431744,159])
                    assert (r['packed_cache'],r['entries'],r['ram_bytes'],r['ram_entries'])==(1073479680,87,367460352,28)
                    assert r['ram_hits']==([367460352,28] if j else [0,0])
                    assert len(pending['ops'])==(1 if j else 2)
                assert r['pipeline']==['ahead',7471104,448,416]
                if exact_cold:
                    oldstep=framed[j];assert r['hashes']==oldstep['hashes']
                    assert list(pending['feedback'])==oldstep['feedback']
                    assert all(pending[key]==oldstep[key] for key in ('input','output','consumed_hash','next_same'))
                print(json.dumps(dict(j=j,**pending,hashes=r['hashes'],common=r['common'],common_h2d=r['projection_h2d'],
                                      ram=r['ram_bytes']),sort_keys=True),file=logs,flush=True)
                pending.clear();j+=1
            stack.enter_context(layer.mlp.down_proj.register_forward_hook(projection))
            stack.enter_context(layer.mlp.register_forward_hook(mlp));stack.enter_context(layer.register_forward_hook(block))
            stack.enter_context(net.model.layers[17].register_forward_pre_hook(onward,with_kwargs=True))
            stack.enter_context(net.register_forward_hook(kv))
            request=dict(old,warm=True)
            if greedy:request.pop('steps')
            result=history(e,b,net,st,order,feedback.ids if greedy else ids,request,**dict(kw,verify=verify))
            assert j==len(result['steps'])==9 and (arm=='stock' or src.call==10)
            opened,allowed=binding[0];assert opened==allowed and len(opened)==(3 if arm=='stock' else 5)
            with open('sources.json','x') as f:json.dump(sorted(str(p) for p in opened),f)
        raise Complete
    with patch.object(g.graph.HostProjections,'__init__',setup),patch.object(g.packed,'history',collect),patch.object(g.packed,'sources',sources):
        try:g.run_cold_loan.run(0,'base',False)
        except Complete:return
    raise RuntimeError('missing complete graph')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    if sys.argv[3:] not in ([],['--greedy'],['--greedy','--exact-cold']):raise ValueError('unknown mode')
    run(int(sys.argv[1]),sys.argv[2],greedy=bool(sys.argv[3:]),exact_cold='--exact-cold' in sys.argv[3:])
