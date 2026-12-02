"""Single-position self-fed Mistral, directly from the W6/23 compressed bank."""
import argparse
import ctypes as ct
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns as clock

import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from anchor_device import DirectEngine, attach_shared
from audit_ffn_floor import MANIFEST, read
from audit_qcompact import LIB
from budget_scope import cgroup, read_bytes, save
from harpq import mixtral_wsl as wsl
from harpq.anchor_residency import sizes
from harpq.b1_reader import cost, placement
from harpq.channel_bands import LEAF, open_band, split_bundle
from harpq.funded_live import physical_exceptions, routing_slots
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import DEVICE_MAP_BYTES, HOST_MAP_BYTES, MAPS, PACKED, decode_map
from harpq.mistral_packing import native_checksum
from harpq.qresident import DirectRow, INDEX, NAME, ROWS
from harpq.qsmall import admission_limits
from harpq.w2_first import length, unwrap
from harpq.w2_sparse import unpage
from harpq.w4_activation import CATALOG, replacement
from native_w2_first import BANK, SIDE, B1Fused, Mixed
from qgroup_study import CRC, GPU
from replay_channel_bands import direct

PROMPTS = {0:'c1ff19adf300d20dafae2ca7bd7b8324bb3f6f08397e3be19c949cdf1dcc9062',
           32:'7d5ec87cf9bc745acdfd6bb1fbe635957c7a3c9cca90fa5cc2463df615b355ad'}
CELL = length(4096,'t1') + 32*sum(length(128,t) for t in ('t1','t2','t3'))


class Live(DirectEngine):
    direct=staticmethod(direct)
    capacity=23*CELL

    def select(self,power):
        return power.argsort(descending=True,stable=True)[:23].sort().values.tolist()

    def setup(self,a,cat,crc):
        self.cat,self.a,self.crc=cat,a,crc
        self.b1=B1Fused(a.b1)
        self.dll=ct.CDLL(str(a.kernel.resolve()))
        self.project=self.dll.hq_funded_project
        self.project.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,*([ct.c_void_p]*4),ct.c_int,ct.c_void_p]
        self.project.restype=ct.c_int
        self.stage=torch.empty(self.capacity,dtype=torch.uint8,pin_memory=True)
        self.child=torch.empty_like(self.stage,device='cuda')
        self.slot=torch.empty(112,dtype=torch.int16,device='cuda')
        self.maps=[];self.ex=[];self.route=[];self.cold=[0,0];self.host_stage=self.stage.numpy()
        self.overlap=[]
        self.load_aux(a,cat)

    def load_aux(self,a,cat):
        mp=read(a.maps/'manifest.json',MAPS)['maps'];sx=read(a.side/'manifest.json',SIDE)['matrices']
        for i in range(32):
            name=f'L{i:02d}.coact';raw,z=direct(a.maps/name,0,32768,32768)
            if sha256(raw).hexdigest()!=mp[name] or cat[str(i)]['map']!=mp[name]:raise ValueError('channel map ancestry')
            p=decode_map(raw,i).astype('i8');self.maps.append([torch.from_numpy(x).cuda() for x in (p,np.argsort(p))])
            n=f'model.layers.{i}.mlp.down_proj';raw,g=direct(a.side/(n+'.top'),0,4096,4096)
            if sha256(raw).hexdigest()!=sx[n]['top']:raise ValueError('exact page identity')
            ix,word=unpage(raw,n,BANK,4096*14336,'top')
            ix,word=physical_exceptions(ix,word,p,4096)
            self.ex.append(torch.from_numpy(np.frombuffer(ix.tobytes()+word.tobytes(),'u1').copy()).cuda())
            self.cold[0]+=z+g;self.cold[1]+=2*p.nbytes+1536

    def put_joint(self,i,k,up,down,pins,blob,parent,slot):
        if sha256(blob).hexdigest()!=pins[1]:return False
        frames=split_bundle(blob,pins[2:]);p=[unwrap(frames[0],up,128*k,4096,'t1',parent,self.crc)]
        root=bytes.fromhex(pins[0])
        for j in (1,2,3):
            p.append(open_band(frames[j],down,k,j,root,32*length(128,f't{j}'),self.crc))
            root=bytes.fromhex(pins[2+j])
        self.host_stage[slot*CELL:(slot+1)*CELL]=np.frombuffer(b''.join(p),'u1')
        return True

    def send_children(self,ids,good,size):
        if size:self.child[:size].copy_(self.stage[:size])
        self.slot.copy_(torch.from_numpy(routing_slots(ids,good)))

    def gather(self,i,up,ids):
        parent=self.reader.ff.admitted[up,'g0'];down=up.replace('up_proj','down_proj')
        catalog=self.cat[str(i)]['pages'];good=[];faults=[];guest=0
        for k in ids:
            pins=catalog[k]
            try:blob,z=self.direct(self.a.joint/f'L{i:02d}.joint',4*k*LEAF,4*LEAF,448*LEAF)
            except FileNotFoundError:
                faults.append([k,'missing']);continue
            guest+=z
            if self.put_joint(i,k,up,down,pins,blob,parent[k],len(good)):good.append(k)
            else:faults.append([k,'invalid'])
        return good,faults,guest

    def finish_children(self,i,ids,batch):
        good,faults,guest=batch
        size=len(good)*CELL
        self.send_children(ids,good,size)
        self.route.append(dict(layer=i,ids=ids,faults=faults,read=guest,h2d=size,slot_bytes=224))

    def request(self,i,up,ids,x,prefix):
        self.finish_children(i,ids,self.gather(i,up,ids))

    def dot(self,buf,i,x,y,down):
        x=x.contiguous()
        rc=self.project(buf.data_ptr(),buf.numel(),self.child.data_ptr(),self.child.numel(),self.slot.data_ptr(),
                        self.ex[i].data_ptr(),x.data_ptr(),y.data_ptr(),int(down),self.stream.cuda_stream)
        if rc:raise RuntimeError(f'funded projection CUDA error {rc}')

    def linear(self,n,x,prefix):
        buf,d=self.acquire(n,x,prefix);r,c=self.index[n]['shape']
        if n not in self.reader.ff.meta:return self.op(buf,x,r,c,d)
        i=int(n.split('.')[2]);p,inv=self.maps[i]
        if n.endswith('gate_proj'):
            y=self.b1(buf,x,r,c,'t',d);self.gate=torch.nn.functional.silu(y).index_select(-1,p);return y
        if n.endswith('up_proj'):
            y=self.b1(buf,x,r,c,'t',1)
            power=(self.gate*y).reshape(112,128).double().square().sum(-1)
            ids=self.select(power)
            self.request(i,n,ids,x,prefix);self.dot(buf,i,x,y,False);return y.index_select(-1,inv)
        y=x.new_empty(1,1,r);self.dot(buf,i,x.index_select(-1,p),y,True);return y


@torch.inference_mode()
def run(a):
    if a.proof and not a.wide:raise ValueError('proof receipts require a wide layout')
    if Path('/mnt/c/Users').exists() or not Path(wsl.WINDOWS_SMI).is_file():
        raise RuntimeError('invalid Windows-drive isolation or GPU admission tool missing')
    cg=cgroup(a.gib);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    start=clock();prompt=np.frombuffer(bound_bytes(a.prompt,PROMPTS[a.row],128),'<i8').tolist()
    if len(prompt)!=16 or any(not 0<=v<ROWS for v in prompt):raise ValueError('prompt')
    if sha256_file(a.att)!=LIB or sha256_file(a.crc)!=CRC or sha256_file(a.kernel)!=a.kernel_pin:raise ValueError('kernel identity')
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices'];base=read(a.bank/'manifest.json',BANK)['matrices']
    fit=read(a.fit,CATALOG,3<<20)['matrices'];ref=read(a.joint/'catalog.json',PACKED,2<<20)
    if (ref['maps'],ref['source'],ref['up'])!=(MAPS,BANK,CATALOG):raise ValueError('catalog ancestry')
    cat=ref['layers'];meta=replacement(base,fit,'diag')
    for n,m in meta.items():
        if n.endswith('gate_proj'):continue
        role=n.rsplit('.',1)[-1].split('_')[0]
        m.update(sha={'g0':cat[n.split('.')[2]][role]},limit=1)
    plan={n:(meta[n]['limit'] if n in meta else 3) for n in ix}
    costs={n:(cost(meta[n],'t',d) if n in meta else sizes(ix[n],d)) for n,d in plan.items()}
    gc,hc,cap=admission_limits(a.gib);torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    crc=native_checksum(a.crc);engine=Live
    if a.wide:
        from wide_funded_engine import wide
        engine=wide(engine)
    if a.down_ahead:
        from funded_down_ahead import down_ahead
        engine=down_ahead(engine)
    def reader(*_,**kw):
        obj=Mixed(a.pack,ix,a.bank,meta,'t',crc)
        if a.down_ahead:
            from harpq.funded_cost import paired_staging
            obj.max_payload,obj.half=paired_staging(obj.max_payload,112*length(4096,'g0'),8<<20)
        return obj
    e=engine(a.pack,ix,a.att,crc,reader_type=reader)
    e.setup(a,cat,crc);scratch=e.capacity+224+32*1536
    e.plan=plan;e.slots=placement(costs,gc-(8<<20)-DEVICE_MAP_BYTES-scratch,hc-(8<<20)-HOST_MAP_BYTES-scratch)
    host_gate=None
    if a.gate_arm:
        from harpq.host_gate_placement import gate_slots
        from host_gate_device import WarmGate
        if not a.wide or a.proof or a.down_ahead or a.clock or not a.host_kernel:
            raise ValueError('gate placement requires the strict wide control')
        e.slots,names=gate_slots(costs,gc-(8<<20)-DEVICE_MAP_BYTES-scratch,hc-(8<<20)-HOST_MAP_BYTES-scratch,a.gib)
        host_gate=WarmGate(e,names,a.gate_arm,a.host_kernel)
    for tier,dev in [('gpu','cuda'),('ram','cpu')]:
        e.pools[tier]=torch.empty(sum(z[2] for z in e.slots.values() if z[0]==tier),dtype=torch.uint8,device=dev)
    rows=DirectRow(a.shared/NAME,bound_bytes(a.rowindex,INDEX,ROWS*32))
    try:
        net,state,order,shared_host,shared_gpu=attach_shared(a.shared,ix,e,stream_input=True);cache=DynamicCache();state.prefix=plan
        torch.cuda.synchronize();ready=clock();steps=[];scores=[];routes=[];generated=[];consumed=[]
        probe=None;profiles=[]
        for pos in range(15+a.new_tokens):
            if a.clock and pos==16:
                from profile_funded_cost import Probe
                probe=Probe(e)
            if probe:probe.reset()
            if host_gate:host_gate.calls=0
            token=prompt[pos] if pos<16 else generated[-1];consumed.append(token)
            e.history.clear();e.route.clear();e.sources.clear();state.names.clear();e.overlap.clear()
            before=read_bytes();t=clock()
            emb=torch.from_numpy(np.frombuffer(rows.read(token),'<u2').copy()).view(torch.bfloat16).cuda().float().view(1,1,4096)
            y=net(inputs_embeds=emb,use_cache=True,past_key_values=cache);z=y.logits[0,0]
            pred=int(z.argmax().item());torch.cuda.synchronize();dt=clock()-t;traffic=read_bytes()-before
            if probe:profiles.append(probe.receipt(dt))
            if pos>=15:generated.append(pred)
            logits=z.cpu().numpy().copy()
            if (not np.isfinite(logits).all() or logits.shape!=(32000,) or pred!=logits.argmax() or
                y.past_key_values is not cache or any(len(ts)!=32 or any(not v.is_cuda or v.shape!=(1,8,pos+1,128)
                    for v in ts) for ts in (cache.key_cache,cache.value_cache)) or state.names!=order or
                [v[:2] for v in e.history]!=[(n,plan[n]) for n in order] or [v['layer'] for v in e.route]!=list(range(32))):
                raise ValueError('graph, cache, prefix or prediction mismatch')
            steps.append(dict(ns=dt,proc_read=traffic,parents=[sum(v[k] for v in e.history) for k in (2,3)],
                              child=[sum(v[k] for v in e.route) for k in ('read','h2d','slot_bytes')],row=8192,
                              **(dict(overlap=list(e.overlap)) if a.down_ahead else {})))
            if host_gate:
                h=host_gate.calls
                steps[-1]['gate_calls_d2h_h2d']=[h,4096*4*h,14336*4*h]
            scores.append(logits);routes.append(list(e.route))
            print('position',pos+1,'elapsed_ms',round(dt/1e6),'generated',generated,flush=True)
        f=a.out/'scores.npy'
        with f.open('xb') as fp:np.save(fp,scores)
        save(a.out/'result.json',dict(gib=a.gib,row=a.row,prompt=PROMPTS[a.row],kernel=a.kernel_pin,bank=PACKED,manifest=MANIFEST,
             gpu=GPU,idle=idle,scope=cg.name,events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text()),
             reserved=torch.cuda.max_memory_reserved(),cap=cap,cache_bytes={k:v.numel() for k,v in e.pools.items()},
             setup_ns=ready-start,cold=e.cold,shared_bytes=[shared_host,shared_gpu],embedding=rows.bytes,steps=steps,routes=routes,
             tokens=consumed,generated=generated,output=sha256_file(f),profiles=profiles,
             **(dict(gate_arm=a.gate_arm,host_kernel=sha256_file(a.host_kernel),gate_slots=names)
                if host_gate else {}),
             mode='proof' if a.proof else 'ahead' if a.down_ahead else 'clock' if a.clock else 'plain',arm='wide30' if a.wide else 'w6-23',
             staging=e.device.numel()))
    finally:rows.close();e.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('prompt','pack','bank','fit','joint','maps','side','shared','rowindex','crc','att','b1','kernel','out'):p.add_argument(n,type=Path)
    p.add_argument('kernel_pin');p.add_argument('row',type=int,choices=PROMPTS);p.add_argument('gib',type=int,choices=(2,4))
    mode=p.add_mutually_exclusive_group();mode.add_argument('--clock',action='store_true');mode.add_argument('--down-ahead',action='store_true')
    p.add_argument('--wide',action='store_true');mode.add_argument('--proof',action='store_true')
    p.add_argument('--gate-arm',choices=('cpu','gpu'));p.add_argument('--host-kernel',type=Path)
    p.add_argument('--new-tokens',type=int,choices=(4,12),default=4);a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
