"""Full sequential Mistral V4 decode on a sealed C prefix. Only live requests touch child files."""
import argparse
import ctypes as ct
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from anchor_device import attach_shared,DirectEngine
from audit_ffn_floor import MANIFEST,read
from audit_qcompact import LIB
from bench_v4_host_gate import BANK,CRC,GPU
from budget_scope import cgroup,read_bytes,save
from harpq import mixtral_wsl as wsl
from harpq.conditional_up import VBANK
from harpq.host_gate_placement import BODY
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.qresident import DirectRow,INDEX,NAME,ROWS
from harpq.qsmall import admission_limits
from harpq.v4_prefix import BOOK,open_table
from harpq.v4_residual_cache import KEYS
from harpq.w4_activation import CATALOG,replacement
from harpq.anchor_residency import sizes
from host_gate_device import WarmGate
from live_funded_mistral import Live
from native_w2_first import B1Fused
from replay_channel_bands import direct,DirectGeometryError,ShortExtentError
from harpq.v4_frame_store import FrameStore,PAYLOAD
from harpq.v4_parent_dma import pack_during_upload
from harpq.v4_history import HISTORIES
from v4_live_packets import Parents

HOT='38afe58eef9b7b3519727e4a0eefa6774f4a9768adb9dd6b9852492ab71cafc1'
KERNEL='9d382ac60336838ec7d0d19093479a002467ec907c0a2314eefca897498e0519'


class Engine(DirectEngine):
    def setup(self,a,cat,crc,hot):
        self.cat=cat;self.bank=a.bank;self.b1=B1Fused(a.b1)
        self.store=FrameStore(hot,crc,direct,(FileNotFoundError,DirectGeometryError,ShortExtentError))
        self.maps=[];self.ex=[];self.cold=[0,0];Live.load_aux(self,a,cat)
        raw,_=direct(a.bank/'table.page',0,4096,4096)
        if sha256(raw).hexdigest()!=BOOK:raise ValueError('wrong V4 table')
        self.table=torch.from_numpy(open_table(raw).astype('f4')).cuda()
        self.stage=torch.empty(72*PAYLOAD,dtype=torch.uint8,pin_memory=True)
        self.child=torch.empty_like(self.stage,device='cuda');self.host_stage=self.stage.numpy()
        self.tags=torch.empty((2,112),dtype=torch.int16,device='cuda')
        self.call=ct.CDLL(str(a.kernel)).hq_v4_role
        p=ct.c_void_p;z=ct.c_size_t
        self.call.argtypes=[p,z,p,z,p,p,p,p,p,ct.c_int,p];self.call.restype=ct.c_int
        self.route=[]

    def linear(self,n,x,plan):
        ff=n.endswith(('up_proj','down_proj'))
        reorder=ff and self.dma_mode!='blocking'
        if not reorder:buf,d=self.acquire(n,x,plan)
        r,c=self.index[n]['shape']
        if '.self_attn.' in n:return self.op(buf,x,r,c,d)
        i=int(n.split('.')[2]);perm,inv=self.maps[i]
        if n.endswith('gate_proj'):
            y=self.b1(buf,x,r,c,'t',d);self.gate=torch.nn.functional.silu(y).index_select(-1,perm);return y
        up=n.endswith('up_proj')
        z=self.gate if up else self.intermediate
        ids=self.rank(z,up)
        if reorder and self.dma_mode in ('overlap','witness'):
            if self.pending or self.event is not None:raise RuntimeError('parent buffer still owned')
            self.event=self.dma_event
            try:
                (buf,d),packed,seen=pack_during_upload(lambda:self.acquire(n,x,plan),
                    lambda:self.pack_role(n,i,up,ids),self.release_host,
                    self.dma_event.query if self.dma_mode=='witness' else None)
            finally:self.event=None
            self.dma_log.append(seen)
        else:
            if reorder:buf,d=self.acquire(n,x,plan)
            packed=self.pack_role(n,i,up,ids)
        tags,payload,hits,bill,faults=packed
        self.copy_role(payload,tags);x=(x if up else x.index_select(-1,perm)).contiguous()
        y=x.new_empty((1,1,r))
        rc=self.call(buf.data_ptr(),buf.numel(),self.child.data_ptr(),payload,self.tags.data_ptr(),self.table.data_ptr(),
            self.ex[i].data_ptr(),x.data_ptr(),y.data_ptr(),int(not up),self.stream.cuda_stream)
        if rc:raise RuntimeError(f'V4 CUDA launch {rc}')
        self.route.append([i,'up' if up else 'down',ids,hits,bill,payload,tags.nbytes,faults])
        if up:
            self.intermediate=self.gate*y
            return y.index_select(-1,inv)
        return y

    @staticmethod
    def rank(z,up):
        return z.reshape(112,128).double().square().sum(-1).argsort(descending=True,stable=True)[:20 if up else 60].tolist()

    def pack_role(self,n,i,up,ids):
        path=self.bank/f'L{i:02d}.joint';tags=np.full((2,112),-1,'<i2');used=hits=bill=0;faults=[]
        if self.ring is not None:self.ring.prepare(path,self.store.request_ranges(i,up,ids))
        if self.auth is not None:
            packed=self.auth.pack(self,n,i,up,ids,tags)
            if packed is not None:return packed
        for rank,k in sorted(enumerate(ids),key=lambda item:item[1]):
            h=1+int(not up and rank<12)
            parts,cost,hits_here,fault=self.store.fetch(path,i,k,'up' if up else 'down',h,n,
                self.reader.roots[n][k],self.cat[str(i)]['pages'][k])
            bill+=cost;hits+=hits_here
            if fault:faults.append((k,fault))
            for j,part in enumerate(parts):
                self.host_stage[used*PAYLOAD:(used+1)*PAYLOAD]=part;tags[j,k]=used;used+=1
        return tags,used*PAYLOAD,hits,bill,faults

    def copy_role(self,payload,tags):
        if payload:self.child[:payload].copy_(self.stage[:payload])
        self.tags.copy_(torch.from_numpy(tags))


@torch.inference_mode()
def run(a):
    cg=cgroup(a.gib);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    if Path('/mnt/c/Users').exists() or any(sha256_file(p)!=h for p,h in
            ((a.kernel,KERNEL),(a.att,LIB),(a.crc,CRC))):raise ValueError('source or isolation')
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    cap=admission_limits(a.gib)[2];torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    length,ids_pin=HISTORIES[a.history_row]
    ids=np.frombuffer(bound_bytes(a.ids,ids_pin,8*length),'<i8')
    hot=np.frombuffer(bound_bytes(a.hot,HOT,KEYS),'?').copy();hot&=bool(a.cache)
    if hot.sum()!=(1791 if a.cache else 0):raise ValueError('wrong cache')
    ix=read(a.attention/'manifest.json',MANIFEST)['matrices'];cat=read(a.bank/'catalog.json',VBANK,2<<20)['layers']
    meta=replacement(read(a.gates/'manifest.json',BANK)['matrices'],
                     read(a.fit,CATALOG,3<<20)['matrices'],'diag')
    gates={n:m for n,m in meta.items() if n.endswith('gate_proj')}
    e=Engine(a.attention,ix,a.att,native_checksum(a.crc),reader_type=lambda *_,**kw:
             Parents(a,ix,gates,cat,native_checksum(a.crc)))
    e.setup(a,cat,native_checksum(a.crc),hot)
    e.dma_mode=a.parent_dma;e.dma_log=[]
    if e.dma_mode in ('overlap','witness'):e.dma_event=torch.cuda.Event()
    e.ring=None
    if a.completion_ring is not None:
        from v4_ready_role import CompletingRing
        if a.role_ring or not a.frame_auth or a.workers!=4 or a.parent_dma!='overlap' or (a.gib,a.cache)!=(4,1):
            raise ValueError('wrong completion treatment')
        e.ring=CompletingRing(a.completion_ring);e.store.read_extent=e.ring.take
    elif a.role_ring is not None:
        from v4_role_ring import RoleRing
        e.ring=RoleRing(a.role_ring);e.store.read_extent=e.ring.take
    e.auth=None
    if a.completion_ring is not None:
        from v4_ready_role import install
        install(e,a.frame_auth)
    elif a.frame_auth is not None:
        from v4_live_auth import Auth
        if e.ring is None:raise ValueError('native verifier requires a role-local queue')
        e.auth=Auth(a.frame_auth,a.workers)
    e.plan={n:(3 if '.self_attn.' in n else 2 if n in gates else 1) for n in ix}
    e.slots={};offsets={'gpu':0,'ram':0};cpu=[]
    for n in ix:
        layer=int(n.split('.')[2])
        if '.self_attn.' in n:tier='gpu';amount=sizes(ix[n],3)[1]
        elif n in gates and layer<(11 if a.gib==2 else 32):
            tier='ram';amount=BODY;cpu.append(n)
        elif n not in gates and (a.gib==4 or n=='model.layers.0.mlp.up_proj'):
            tier='ram';amount=112*36*4096
        else:continue
        e.slots[n]=tier,offsets[tier],amount;offsets[tier]+=amount
    if offsets!={'gpu':1027604480,'ram':369793536 if a.gib==2 else 2084683776}:raise ValueError('different weight placement')
    e.pools={k:torch.empty(count,dtype=torch.uint8,device='cuda' if k=='gpu' else 'cpu') for k,count in offsets.items()}
    host=WarmGate(e,cpu,'cpu',a.host);rows=DirectRow(a.shared/NAME,bound_bytes(a.index,INDEX,ROWS*32))
    try:
        net,state,order,_,_=attach_shared(a.shared,ix,e,stream_input=True);state.prefix=e.plan
        kv=DynamicCache();scores=[];traces=[];steps=[];profile=None
        for pos,token in enumerate(ids):
            if (a.profile or a.service_profile) and pos==16:
                from v4_live_profile import Profile,ServiceProfile
                profile=(ServiceProfile if a.service_profile else Profile)(e,host)
            host.calls=0;e.history.clear();e.sources.clear();e.route.clear();state.names.clear()
            io=read_bytes();t=monotonic_ns()
            emb=torch.from_numpy(np.frombuffer(rows.read(int(token)),'<u2').copy()).view(torch.bfloat16).cuda().float().view(1,1,4096)
            out=net(inputs_embeds=emb,use_cache=True,past_key_values=kv);z=out.logits[0,0]
            pred=int(z.argmax().item());torch.cuda.synchronize();elapsed=monotonic_ns()-t;charged=read_bytes()-io
            raw=z.cpu().numpy().copy()
            if (not np.isfinite(raw).all() or pred!=raw.argmax() or state.names!=order or out.past_key_values is not kv or
                any(len(ts)!=32 or any(not v.is_cuda or v.shape!=(1,8,pos+1,128) for v in ts)
                    for ts in (kv.key_cache,kv.value_cache)) or len(e.route)!=64 or
                [(x[0],x[1]) for x in e.history]!=[(n,e.plan[n]) for n in order]):
                raise ValueError('incomplete live graph or unhealthy required prefix')
            steps.append(dict(ns=elapsed,proc=charged,parents=[sum(v[j] for v in e.history) for j in (2,3)],
                              gate_calls=host.calls,valid=int(e.store.valid.sum())))
            if profile:steps[-1]['profile']=profile.finish(elapsed)
            if e.ring is not None:
                if e.ring.pending or len(e.ring.log)!=64:raise RuntimeError('incomplete live V4 queue plan')
                steps[-1]['ring']=e.ring.log;e.ring.log=[]
            if e.dma_mode!='blocking':
                if len(e.dma_log)!=(0 if e.dma_mode=='ordered' else 64) or e.pending:
                    raise RuntimeError('incomplete parent handoff')
                steps[-1]['parent_dma']=[e.dma_mode,e.dma_log];e.dma_log=[]
            if e.auth is not None:
                steps[-1]['frame_auth']=[e.auth.workers,e.auth.log];e.auth.log=[]
            if a.completion_ring is not None:
                if len(e.ring.receipts)!=64:raise RuntimeError('missing completion role')
                steps[-1]['joined']=e.ring.receipts;e.ring.receipts=[]
            scores.append(raw);traces.append(list(e.route));print('position',pos,'ms',round(elapsed/1e6),flush=True)
        dest=a.out/'scores.npy'
        with dest.open('xb') as f:np.save(f,np.stack(scores))
        save(a.out/'result.json',dict(gpu=GPU,idle=idle,scope=cg.name,gib=a.gib,cap=cap,cache=a.cache,
             events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text()),
             reserved=torch.cuda.max_memory_reserved(),pool=offsets,frame_bytes=e.store.frames.nbytes,
             index_bytes=e.store.slots.nbytes+e.store.valid.nbytes,ids=ids_pin,hot=HOT,bank=VBANK,kernel=KERNEL,
             steps=steps,traces=traces,scores=sha256_file(dest)))
    finally:
        if e.ring is not None:e.ring.close()
        e.close();rows.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ids','hot','attention','bank','gates','fit','maps','side','shared','index','att','b1','host','kernel','crc','out'):
        p.add_argument(k,type=Path)
    profiles=p.add_mutually_exclusive_group()
    profiles.add_argument('--profile',action='store_true')
    profiles.add_argument('--service-profile',action='store_true')
    p.add_argument('--history-row',type=int,choices=HISTORIES,default=0)
    p.add_argument('--role-ring',type=Path)
    p.add_argument('--completion-ring',type=Path)
    p.add_argument('--parent-dma',choices=('blocking','ordered','overlap','witness'),default='blocking')
    p.add_argument('--frame-auth',type=Path);p.add_argument('--workers',choices=(1,4),type=int,default=4)
    p.add_argument('gib',choices=(2,4),type=int);p.add_argument('cache',choices=(0,1),type=int);a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
