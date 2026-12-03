"""Row 4 only: downstream consumes the native projection on its original CUDA stream."""
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import measure_elastic_host as model
from live_projection import check_step

NAME='model.layers.16.mlp.down_proj'
IMAGE='ac849410e95517dd0197bf80335bd03d63693b0d339ff7041d45a84af1d0157b'


class Native:
    def __init__(self,root):
        self.lib=C.CDLL(str(root/'live.so'))
        blob=(Path(os.environ['SEALED'])/'emit.cubin').read_bytes()
        assert sha256(blob).hexdigest()==IMAGE
        self.s=C.c_void_p()
        self.lib.hq_open_projection.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
        self.lib.hq_submit_projection.argtypes=[C.c_void_p]*7+[C.c_int]
        self.lib.hq_close_projection.argtypes=[C.c_void_p]
        assert self.lib.hq_open_projection(C.byref(self.s),C.c_char_p(blob))==0
    def submit(self,p,w,x,y,t):
        rc=self.lib.hq_submit_projection(self.s,t.cuda.current_blas_handle(),t.cuda.current_stream().cuda_stream,
                                         p.data_ptr(),w.data_ptr(),x.data_ptr(),y.data_ptr(),x.shape[-2])
        if rc:raise RuntimeError(f'native projection rejected: {rc}')
    def close(self):assert self.lib.hq_close_projection(self.s)==0


def run(mode):
    assert mode in ('reference','native')
    t=model.graph.t; orig_hist=model.packed.history;root=Path(os.environ['FX'])
    def history(e,b,net,st,order,ids,old,**kw):
        assert old['warm'] and old['row']==4 and st.one_matrix is e and e.common is b
        layer=net.model.layers[16];mod=layer.mlp.down_proj; assert mod.name==NAME and mod.pilot is st
        assert NAME in b.ram.plan and NAME not in b.plan and b.ram.plan[NAME]==33030144
        orig=mod.forward;session=Native(root) if mode=='native' else None
        j=0;pending={}; records=[]
        def stats():return b.calls,b.paid,b.copies,b.sent,b.ram.hits,b.ram.hit_bytes
        def project(x):
            assert not pending
            n=1 if j else 16
            assert x.shape==(1,n,14336) and x.is_contiguous() and x.is_cuda and x.dtype==t.float32
            assert not t.backends.cuda.matmul.allow_tf32 and not t.is_autocast_enabled()
            a=stats()
            if session is None:y=orig(x)
            else:
                st.names.append(NAME)
                captured=[]
                def consume(p,w,six,rotary=False):
                    assert not captured and not six and not rotary and p.is_cuda and p.dtype==t.uint8 and p.is_contiguous()
                    assert p.nbytes==33030144 and w.shape==(4096,14336) and w.is_cuda and w.dtype==t.float32
                    assert w.is_contiguous() and w.data_ptr()==e.w[0].data_ptr()
                    captured.append((p,w));return w
                with patch.object(model.graph,'expand',consume):w=b[NAME]
                assert len(captured)==1 and captured[0][1] is w
                y=t.empty((1,n,4096),device=x.device,dtype=t.float32)
                session.submit(captured[0][0],w,x,y,t)
            assert y.shape==(1,n,4096) and y.is_cuda and y.is_contiguous() and y.dtype==t.float32
            diff=[v-u for u,v in zip(a,stats(),strict=True)]
            xb=x.detach().cpu().numpy().tobytes();yb=y.detach().cpu().numpy().tobytes()
            # Raw reference activations stay private; native compute never reads them.
            if mode=='reference':
                for kind,data in (('x',xb),('y',yb)):
                    with open(f'{j}.{kind}.f32','xb') as f:f.write(data)
            r=dict(j=j,tokens=n,read=diff[:2],h2d=diff[2:4],hits=diff[4:],input=sha256(xb).hexdigest(),
                   output=sha256(yb).hexdigest(),d2h=[len(xb),len(yb)])
            pending.update(record=r,y=y)
            return y
        def mlp_out(_,args,value):
            assert value is pending.pop('y')
            pending['used']=True
        def block_out(_,args,value):
            t0=value[0] if isinstance(value,tuple) else value
            assert pending.pop('used') and t0.is_cuda
            pending['block']=t0
        def next_block(_,args,kwargs):
            nonlocal j
            inp=args[0] if args else kwargs['hidden_states']
            r=pending.pop('record')
            r['next_same']=inp is pending.pop('block')
            check_step(r,j)
            print(json.dumps(r,sort_keys=True),file=log,flush=True)
            records.append(r);j+=1
        with open('projection.jsonl','x') as log,patch.object(mod,'forward',project), \
             layer.mlp.register_forward_hook(mlp_out),layer.register_forward_hook(block_out), \
             net.model.layers[17].register_forward_pre_hook(next_block,with_kwargs=True):
            try: result=orig_hist(e,b,net,st,order,ids,old,**kw)
            finally:
                if session:
                    t.cuda.synchronize();session.close()
        assert j==9 and len(records)==9 and not pending
        return result
    with patch.object(model.packed,'history',history):
        model.run('all')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run(sys.argv[1])
