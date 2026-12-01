"""Single-GPU packed Mistral clock. Keep weights compressed at all cache tiers."""
from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import silu
from transformers.cache_utils import DynamicCache
from anchor_device import DirectEngine,attach_shared
from harpq import mixtral_wsl as wsl
from harpq.anchor_residency import expected_step
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.qcompact import K,limits
from harpq.qcompact_kernel import Mixed
from harpq.qleaf import LeafIndex,open_pages,read_selected
from harpq.qlang import depth
from qcompact_oracle import setup,tokens,save
from qswap_wire import PACKAGE,MAP,PROBE,MANIFEST,GPU,write


class Packed:
    def configure_reader(self,a,idx,gc,rc,reader_args):
        return gc,rc

    def __init__(self,a,idx,layers,maps):
        self.mode=a.mode;self.maps=maps;self.crc=native_checksum(a.crc)
        self.micro=getattr(a,"micro",False)
        self.fixed_policy=getattr(a,'physical_fixed_bands',None)
        from harpq.fixed_band_slot import OneBundle,calibrated_pages
        self.bundle=OneBundle() if self.fixed_policy=='retain' else None
        self.selector_slot=False
        if getattr(a,'mc1_selector',None):
            from harpq.mc1_physical_selector import policy
            selector,self.selector_slot=policy(a.mc1_selector)
            if self.fixed_policy or not a.mc1_down_kernel:raise ValueError('mixed selector experiment')
            self.fixed_policy=selector=='staticmicro'
            self.bundle=OneBundle() if self.selector_slot else None
        if self.micro and not getattr(a,"leaf_queue",None):raise ValueError("band clock requires exact queued reads")
        self.baseplan={n:(2 if n.endswith(".up_proj") else 4 if n.endswith(".down_proj") and
                       int(n.split(".")[2]) in layers else depth(n,"full")) for n in idx}
        self.mats=dict(idx);self.catalogs={};self.fds={}
        pkg=json.loads(bound_bytes(a.group/"result.json",PACKAGE,1<<20))
        if pkg["manifest"]!=MANIFEST or pkg["map"]!=MAP:raise ValueError("unbound pages")
        for n,m in pkg["matrices"].items():
            if (a.packs/(n+".2")).exists():raise ValueError("original up visible")
            self.mats[n]=m
            self.catalogs[n]=LeafIndex(bound_bytes(a.group/(n+".table"),m["catalog"],m["table_bytes"]),
                                       m["catalog"],n,MAP,14336)
            fd=open_pages(a.group/(n+".pages"),3584)
            if fd is None or not fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT:raise ValueError("not direct")
            self.fds[n]=fd
        if len(self.catalogs)!=32:raise ValueError("missing catalogs")
        gc,rc=limits(a.budget,a.mode)
        if getattr(a,"placement",None):
            from harpq.qresident import capacity
            gc,rc,_=capacity(a.budget,a.placement)
        if getattr(a,"host_gib",None) is not None:
            from harpq.qsmall import admission_limits
            gc,rc,_=admission_limits(a.host_gib)
        replay=getattr(a,'layer_replay',False)
        self.cellop=None
        reader_args={}
        if getattr(a,'mc1_down_kernel',None):
            from anchor_device import CellFused
            from harpq.down_generation import FUSED,MixedReader,load_down
            matched=(getattr(a,'teacher64',False) and not a.own_wire and a.host_gib==2 and
                     a.mc1_selector=='dynamic-retain' and not a.causal_block64 and not a.page_clamp and
                     not a.selector_panel and not a.physical_fixed_bands)
            if (sha256_file(a.mc1_down_kernel)!=FUSED or not (a.own_wire or matched) or not a.layer_prefill or
                    not self.micro or a.host_gib not in (2,4) or replay):
                raise ValueError('expected the qualified MC1 decode worker')
            self.cells=load_down(a.packs,idx);self.mats.update(self.cells)
            self.cellop=CellFused(a.mc1_down_kernel);self.down_calls=[]
            reader_args['reader_type']=MixedReader
        gate_arm=getattr(a,'development_gates',None)
        if gate_arm:
            from harpq.mistral_gate_history import apply_catalog,catalog
            if not (self.cellop and matched) or gate_arm not in ('control','fit'):
                raise ValueError('isolated incremental MC1 development only')
            overlay=a.packs/'gates.json'
            if gate_arm=='fit':
                self.mats=apply_catalog(self.mats,catalog(overlay,MANIFEST))
            elif overlay.exists():raise ValueError('calibrated manifest visible in control')
            self.gate_history=[]
        gc,rc=self.configure_reader(a,idx,gc,rc,reader_args)
        self.base=DirectEngine(a.packs,self.mats,a.kernel,self.crc,plan=self.baseplan,gpu_bytes=0 if replay else gc,ram_bytes=0 if replay else rc,
                               auth_workers=4,fenced_upload=True,**reader_args)
        if replay:
            from harpq.layer_replay import arenas
            from harpq.anchor_residency import sizes
            self.layer_slots,count=arenas({n:sizes(m,self.baseplan[n])[1] for n,m in self.mats.items()})
            if not 0<count<=gc:raise ValueError('layer exceeds old GPU packet budget')
            self.base.pools['gpu']=torch.empty(count,dtype=torch.uint8,device='cuda')
        self.op=Mixed(a.kernel);self.gate=None
        self.host_alloc=torch.empty(K*4096+4095,pin_memory=True,dtype=torch.uint8)
        o=(-self.host_alloc.data_ptr())%4096;self.host=self.host_alloc[o:o+K*4096]
        self.tmp=torch.empty_like(self.host,device="cuda")
        self.pool=torch.empty((32,K*4096),device="cuda",dtype=torch.uint8) if a.mode=="static" else None
        self.event=torch.cuda.Event();self.pending=False
        self.probe=getattr(a,"page_probe",False)
        if self.probe:
            if self.mode!="scan":raise ValueError("probe requires contiguous scan")
            self.dma_events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(32)]
        self.scan_alloc=np.empty((14<<20)+4095,dtype="u1");o=(-self.scan_alloc.ctypes.data)%4096
        self.scan=self.scan_alloc[o:o+(14<<20)];self.scan.fill(0)
        self.ahead=None
        self.serial_exact=getattr(a,"serial_exact",False)
        if self.serial_exact and (self.mode!="scan" or self.probe or getattr(a,"ahead",False) or getattr(a,"leaf_queue",None)):
            raise ValueError("incompatible exact serial experiment")
        self.queue=None
        if getattr(a,"leaf_queue",None):
            from harpq.leaf_queue import LeafQueue
            if self.mode!="scan" or self.probe or getattr(a,"ahead",False):raise ValueError("incompatible queue arm")
            self.queue=LeafQueue(a.leaf_queue,64)
        if getattr(a,"ahead",False):
            from harpq.qscan import OneAhead
            if self.mode!="scan" or self.probe:raise ValueError("look-ahead needs ordinary scan")
            self.ahead=OneAhead(self.scan,lambda fd,b:os.preadv(fd,[b],0))
        self.perm={};self.inv={};self.fixed={};self.staticmap={}
        self.offset=torch.arange(K,dtype=torch.int32,device="cuda")
        for i,(p,s) in maps.items():
            self.perm[i]=torch.from_numpy(p.astype("int64")).cuda();self.inv[i]=torch.from_numpy(np.argsort(p)).cuda()
            ranked=calibrated_pages(s) if self.fixed_policy else s[:K].copy()
            ids=np.sort(ranked).astype("int64")
            self.fixed[i]=(ranked,ids)
            slot=torch.full((3584,),-1,dtype=torch.int32,device="cuda")
            slot.scatter_(0,torch.from_numpy(ids).cuda(),self.offset);self.staticmap[i]=slot
        self.reset()

    def reset(self):
        if self.bundle:self.bundle.clear()
        if self.pending:self.event.synchronize();self.pending=False
        self.base.release_host();self.base.filled.clear();self.base.reader.receipts.clear()
        self.pgfilled=set();self.gate=None

    def begin(self):
        self.base.history.clear();self.base.sources.clear();self.ranked={};self.bills={}
        if self.probe:self.spans=[]
        if self.ahead:
            if self.ahead.pending is not None:raise ValueError("read crossed a token boundary")
            self.look=[]
        if self.queue:self.queue_bills=[]

    def pages(self,n,i,ids):
        if self.probe:t0=time.perf_counter_ns()
        parents=self.base.reader.receipts[(n,1,self.mats[n]["sha"][1])]
        if self.bundle:
            tag=(n,tuple(parents),ids.tobytes())
            if self.bundle.lookup(tag):
                self.queue_bills.append([i,0,0,0,0,0])
                return self.tmp,(0,0,0)
        if self.mode=="static" and i in self.pgfilled:return self.pool[i],(0,0,0)
        if self.pending:self.event.synchronize();self.pending=False
        if self.probe:t1=time.perf_counter_ns()
        out=self.host.numpy().reshape(K,4096);fd=self.fds[n];idx=self.catalogs[n]
        if self.queue:
            bill=self.queue.read(fd,out.reshape(-1),ids,idx.count)
            calls,_,_,nr,_=bill;self.queue_bills.append([i,*bill])
            for j,h in enumerate(ids):idx.verify(int(h),parents[h//32],out[j].tobytes(),self.crc)
        elif self.mode=="scan" and not self.serial_exact:
            if self.probe:t2=time.perf_counter_ns()
            if self.ahead:
                nr,cost=self.ahead.consume(n,fd)
                if cost is not None:self.look.append([i,*cost])
            else:nr=os.preadv(fd,[self.scan],0)
            if self.probe:t3=time.perf_counter_ns()
            if nr!=self.scan.size:raise OSError("short sequential residual")
            np.take(self.scan.reshape(-1,4096),ids,axis=0,out=out)
            if self.probe:t4=time.perf_counter_ns()
            if self.ahead and i<31:
                nxt=f"model.layers.{i+1}.mlp.up_proj"
                if nxt in self.base.filled:
                    from harpq.qleaf import HEAD
                    catalog=self.catalogs[nxt];mat=self.mats[nxt]
                    receipts=self.base.reader.receipts
                    links=receipts.get((nxt,1,mat["sha"][1]),[])
                    parents_ok=((nxt,0,mat["sha"][0]) in receipts and self.baseplan[nxt]==2 and
                                b"".join(links)==catalog.data[HEAD.size:catalog.start])
                    self.ahead.schedule(nxt,self.fds[nxt],resident=True,parents_ok=parents_ok)
            for j,h in enumerate(ids):idx.verify(int(h),parents[h//32],out[j].tobytes(),self.crc)
            if self.probe:t5=time.perf_counter_ns()
            calls=1
        else:
            calls=read_selected(fd,memoryview(out.reshape(-1)),ids,idx,parents,self.crc);nr=out.size
        dev=self.pool[i] if self.mode=="static" else self.tmp
        if self.probe:self.dma_events[i][0].record()
        dev.copy_(self.host,non_blocking=True)
        if self.probe:self.dma_events[i][1].record()
        self.event.record();self.pending=True
        if self.bundle:self.bundle.publish(tag)
        if self.probe:self.spans.append([i,t1-t0,t2-t1,t3-t2,t4-t3,t5-t4,time.perf_counter_ns()-t5])
        if self.mode=="static":self.pgfilled.add(i)
        return dev,(nr,out.size,calls)

    def decision(self,i,g,pos=None):
        if self.mode=="static" or self.fixed_policy:
            ranked,ids=self.fixed[i];return ranked,ids,self.staticmap[i]
        ordered=g.double().square().index_select(-1,self.perm[i])
        if self.micro:
            energy=ordered.reshape(448,32).sum(-1)
            bands=energy.argsort(descending=True,stable=True)[:59]
            if getattr(self,'clamp',None):
                applied=self.clamp.choose(pos,i,bands.cpu().numpy())
                bands=torch.from_numpy(applied.astype('i8')).cuda()
            observed=bands
            if getattr(self,'boundary',None) and (pos,i)==(8,20):
                bands=torch.from_numpy(self.boundary.apply(pos,i,bands.cpu().numpy())).cuda()
            ix=(bands[:,None]*8+self.offset[:8]).reshape(K)
            if getattr(self,'witness',None) and (pos,i) in self.witness.sites:
                self.witness.add(pos,i,g,self.maps[i][0],energy.cpu().numpy(),observed.cpu().numpy())
        else:ix=ordered.reshape(3584,4).sum(-1).argsort(descending=True,stable=True)[:K]
        ranked=ix.cpu().numpy().astype("<u2");ids=np.sort(ranked).astype("int64")
        slot=torch.full((3584,),-1,dtype=torch.int32,device="cuda")
        slot.scatter_(0,ix.sort().values,self.offset)
        return ranked,ids,slot

    def linear(self,n,x,prefix):
        i=int(n.split(".")[2])
        if n.endswith(".up_proj"):
            if self.gate is None or self.gate[0]!=i:raise ValueError("wrong gate")
            _,g=self.gate;self.gate=None
            if getattr(self,"prompt_block",False):
                count=self.prompt_block
                if count not in (16,64) or x.shape!=(1,count,4096) or g.shape!=(1,count,14336):
                    raise ValueError("unexpected block shape")
                buf,d=self.base.acquire(n,x,self.baseplan)
                if d!=2:raise ValueError("missing W4 parent in prefill")
                ys=[];ranks=[];bills=[]
                for j in range(count):
                    ranked,ids,slot=self.decision(i,g[:,j:j+1],j)
                    page,bill=self.pages(n,i,ids)
                    ys.append(self.op(buf,page,slot,x[:,j:j+1].contiguous(),14336))
                    ranks.append(ranked);bills.append(bill)
                self.ranked[i]=np.stack(ranks);self.bills[i]=bills
                return torch.cat(ys,dim=1).index_select(-1,self.inv[i])
            ranked,ids,slot=self.decision(i,g,getattr(self,'decode_pos',None))
            self.ranked[i]=ranked
            buf,d=self.base.acquire(n,x,self.baseplan)
            if d!=2:raise ValueError("missing W4 parent in scored run")
            page,self.bills[i]=self.pages(n,i,ids)
            return self.op(buf,page,slot,x,14336).index_select(-1,self.inv[i])
        if self.gate is not None:raise ValueError("stale gate")
        if self.cellop is not None and n in self.cells:
            buf,d=self.base.acquire(n,x,self.baseplan)
            y=self.cellop(buf,x,*self.cells[n]['shape'],d);self.down_calls.append([i,d])
            return y
        y=self.base.linear(n,x,self.baseplan)
        if n.endswith(".gate_proj"):
            self.gate=(i,silu(y))
            if hasattr(self,'gate_history'):
                logical,d,r,h=self.base.history[-1]
                if logical!=n or d!=2 or any((n,j,self.mats[n]['sha'][j]) not in self.base.reader.receipts for j in (0,1)):
                    raise ValueError('gate served without validated W4 ancestry')
                self.gate_history.append([i,d,self.base.sources[-1],r,h])
        return y

    def close(self):
        if self.ahead:self.ahead.close()
        if self.queue:self.queue.close()
        if self.pending:self.event.synchronize()
        self.base.close()
        for fd in self.fds.values():os.close(fd)


@torch.inference_mode()
def run(a):
    if getattr(a,'two_ready',None):
        from two_ready_worker import run as serve
        return serve(a,Packed)
    wire=None
    teacher=getattr(a,"teacher64",False)
    block=getattr(a,"causal_block64",False)
    replay=getattr(a,'layer_replay',False)
    fixed=getattr(a,'physical_fixed_bands',None)
    if fixed and not (teacher and replay and a.mode=='scan' and a.micro and a.leaf_queue and
                      a.host_gib in ((4,) if fixed=='reload' else (2,4))):
        raise ValueError('fixed bands require the registered physical teacher worker')
    if block and replay:raise ValueError('two exclusive teacher schedules')
    if (block or replay) and (not teacher or getattr(a,'page_clamp',None) or getattr(a,'selector_panel',None)):
        raise ValueError("64-position blocks require unaided teacher forcing")
    if teacher:
        import sys
        from harpq.micro_teacher import Teacher64,parse_inputs
        if (a.own_wire or not a.layer_prefill or a.host_gib not in (2,4) or
                a.wiki.exists() or a.play.exists()):raise ValueError("invalid matched-history worker")
        wire=Teacher64(parse_inputs(sys.stdin.read(2048)),block=block or replay)
    if getattr(a,"own_wire",False):
        import sys
        from harpq.micro_wire import OwnStream
        if a.host_gib not in (2,4) or a.wiki.exists() or a.play.exists():
            raise ValueError("wire requires an admitted worker with both full panels hidden")
        wire=OwnStream(sys.stdin.read(2048),lambda *fields:print(*fields,time.monotonic_ns(),flush=True))
    witness_path=getattr(a,"client_library",None)
    client_mode=getattr(a,"client_mode",None)
    gpu=GPU
    if witness_path is not None or client_mode is not None:
        if (wire is None or not a.layer_prefill or client_mode not in ("identity","cap")
                or witness_path is None or 'HARPQ_ADMISSION_FD' not in os.environ):
            raise ValueError("client witness requires the supervised prompt-only layer worker")
        gpu=wsl.full_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
        if client_mode=="identity" and gpu!=GPU:raise ValueError("not the qualified WSL GPU")
    idle,layers,idx,maps=setup(a,native_client=gpu if client_mode=="cap" else None)
    placement=getattr(a,"placement",None);rows=None;cg=None
    admission=getattr(a,"host_gib",None)
    if admission is not None:
        if (a.budget,placement,a.mode,a.micro,bool(a.leaf_queue),bool(a.host_down))!=("small","row","scan",True,True,False):
            raise ValueError("not the quality-qualified eight-page worker")
        from budget_scope import read_bytes
    if placement:
        from budget_scope import cgroup
        from harpq.qresident import capacity,DirectRow,INDEX,NAME,ROWS,WIDTH
        cg=cgroup(4 if admission is None else admission);_,_,cap=capacity(a.budget,placement)
        torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    start=time.perf_counter_ns()
    if placement=="row":
        rows=DirectRow(a.shared/NAME,bound_bytes(a.row_index,INDEX,ROWS*32))
    e=Packed(a,idx,layers,maps)
    try:
        if getattr(a,'page_clamp',None):
            from harpq.page_clamp import load_clamp
            if not teacher or a.selector_panel or admission!=2:raise ValueError("diagnostic-only page plan")
            arm,key,plan=a.page_clamp;e.clamp=load_clamp(Path(plan),key,wire.history,arm)
        if getattr(a,'selector_panel',None):
            from micro_selector_capture import Capture
            if not teacher:raise ValueError("selector capture requires teacher64")
            e.witness=Capture(a.selector_panel,64)
        if getattr(a,'free_rank_witness',False):
            from micro_selector_capture import Capture
            if not a.own_wire or teacher or not a.layer_prefill or admission!=2:
                raise ValueError("expected isolated free16 physical rank diagnostic")
            e.witness=Capture('free-play',31)
        if getattr(a,'mc1_rank_witness',False):
            from micro_selector_capture import Capture
            if e.cellop is None or admission!=2:raise ValueError('MC1 narrow-cap witness required')
            e.witness=Capture('mc1-wiki',16)
        if getattr(a,'mc1_quarter_probe',False):
            from micro_selector_capture import Capture
            if a.mc1_selector!='dynamic-retain' or e.cellop is None or admission!=2 or not a.layer_prefill:
                raise ValueError('quarter capture requires the original dynamic streamed configuration')
            e.witness=Capture('quarter-play64',16)
        if getattr(a,'mc1_layer20',None):
            from harpq.mc1_layer20_intervention import Boundary
            if not (a.mc1_quarter_probe and a.own_wire and not teacher):
                raise ValueError('one-site intervention requires the observed physical request')
            e.boundary=Boundary(a.mc1_layer20,wire.inputs,wire.horizon)
        host_down=None
        if getattr(a,"host_down",None):
            from qhost_full import HostDown
            if (a.budget,placement,a.mode)!=("large","row","scan"):raise ValueError("host arm outside scope")
            host_down=HostDown(e.base,a.host_down);e.base.linear=host_down.linear
        net,state,order,_,shared=attach_shared(a.shared,idx,e,stream_input=rows is not None);torch.cuda.synchronize()
        init=time.perf_counter_ns()-start;rec={}
        for key in (("teacher",) if teacher else ("own",) if wire else ("wiki","play") if a.rep==0 else ("play","wiki")):
            cache=DynamicCache();e.reset();logits=[];choices=[];items=[]
            if getattr(a,"capture_down",False):
                from harpq.qhost import DownWitness
                witness=DownWitness(32,14336,4096);linear=e.base.linear
                def observe(n,x,prefix):
                    y=linear(n,x,prefix)
                    if n.endswith(".down_proj"):
                        witness.add(int(n.split(".")[2]),x.flatten().cpu().numpy(),y.flatten().cpu().numpy())
                    return y
                e.base.linear=observe
            if wire:wire.ready()
            prefill=None
            sequence=enumerate(wire.inputs if wire else tokens(a,key))
            if replay:
                from micro_replay_forward import forward
                prefill,x,c=forward(wire,net,e,rows,state,order,cache)
                logits.extend(x);choices.extend(c);sequence=()
            elif getattr(a,"layer_prefill",False):
                from itertools import islice
                from micro_layer_forward import forward
                if not wire:raise ValueError("layerwise prefill requires the prompt-only wire")
                count=64 if block else 16
                prefill,x,c=forward(wire,net,e,rows,state,order,cache,count=count)
                logits.extend(x);choices.extend(c);sequence=islice(sequence,count,None)
            for t,token in sequence:
                if getattr(e,'witness',None) or getattr(e,'clamp',None):e.decode_pos=t
                if host_down:host_down.begin()
                e.begin();state.names.clear();state.prefix=e.baseplan
                inp=torch.tensor([[int(token)]],device="cuda");torch.cuda.synchronize()
                if admission is not None:io0=read_bytes()
                begin=time.perf_counter_ns()
                if rows is None:
                    y=net(input_ids=inp,past_key_values=cache,use_cache=True)
                else:
                    before=rows.bytes
                    words=torch.from_numpy(np.frombuffer(rows.read(int(token)),dtype="<u2").copy())
                    bf16=words.view(torch.bfloat16).to(device="cuda")
                    rowbill=[rows.bytes-before,bf16.numel()*bf16.element_size()]
                    y=net(inputs_embeds=bf16.float().reshape(1,1,4096),past_key_values=cache,use_cache=True)
                choice=int(y.logits[0,0].argmax());torch.cuda.synchronize();wall=time.perf_counter_ns()-begin
                if wire:wire.accept(t,int(token),choice)
                if state.names!=order or y.past_key_values is not cache or len(e.ranked)!=32 or len(e.bills)!=32:
                    raise ValueError("incomplete graph")
                arrays=(*cache.key_cache,*cache.value_cache)
                if len(arrays)!=64 or any(not z.is_cuda or z.shape!=(1,8,t+1,128) for z in arrays):raise ValueError("KV")
                h=e.base.history
                if any(d!=e.baseplan[n] for n,d,_,_ in h):raise ValueError("unplanned fallback")
                base=[sum(q[j] for q in h) for j in (2,3)]
                expected=expected_step(e.mats,e.baseplan,e.base.slots,t>0)
                if host_down:
                    from harpq.qhost import host_bill
                    expected,extra=host_bill(t>0,expected,host_down.count,host_down.replaced)
                if base!=expected:raise ValueError("unpriced residency")
                b=np.asarray(list(e.bills.values())).sum(0).tolist()
                hits={tier:e.base.sources.count(tier) for tier in ("gpu","ram","disk")}
                items.append(dict(ns=wall,input=int(token),next=choice,base=base,pages=b,sources=hits))
                if teacher and e.cellop is not None:items[-1]['cuda_kv_length']=int(arrays[0].shape[2])
                if admission is not None:items[-1]["guest_read_bytes"]=read_bytes()-io0
                if e.ahead:
                    if [v[0] for v in e.look]!=(list(range(1,32)) if t else []):raise ValueError("unpriced speculative read")
                    items[-1]["look"]=e.look
                if e.queue:items[-1]["leaf_queue"]=e.queue_bills
                if e.probe:
                    from harpq.qscan import account
                    spans=[[*s,round(e.dma_events[s[0]][0].elapsed_time(e.dma_events[s[0]][1])*1e6)] for s in e.spans]
                    account(spans,wall);items[-1]["scan_spans"]=spans
                if placement:items[-1]["embedding"]=rowbill if rows is not None else [0,0]
                if host_down:items[-1].update(host_dot_io=extra,repack_ns=host_down.repack_ns)
                logits.append(y.logits[0,0].cpu().numpy().copy());choices.append(np.stack([e.ranked[i] for i in range(32)]))
            rec[key]=dict(archive=save(a.out,key,logits,choices),steps=items)
            if teacher and (wire.pos!=64 or len(items)!=(0 if block or replay else 48)):raise ValueError("short teacher run")
            if prefill is not None:rec[key]["prefill"]=prefill
            if getattr(a,"capture_down",False):
                e.base.linear=linear
                x,y=witness.finish(len(items));dest=a.out/(key+"-down.npz")
                with dest.open("xb") as f:np.savez(f,x=x,y=y)
                rec[key]["down"]=sha256_file(dest)
            if not wire:print(key,"done",flush=True)
        result=dict(gpu=gpu,idle=idle,manifest=MANIFEST,package=PACKAGE,probe=PROBE,map=MAP,mode=a.mode,
            budget=a.budget,rep=a.rep,kernel=sha256_file(a.kernel),init_ns=init,panels=rec,
            shared_gpu=shared,pool={k:v.numel() for k,v in e.base.pools.items()},static_gpu=0 if e.pool is None else e.pool.numel(),
            peak_reserved=torch.cuda.max_memory_reserved())
        if e.cellop is not None:
            from harpq.down_generation import FUSED,PACK,verify_calls
            if teacher:
                from harpq.mc1_decode_history import verify_history_calls
                verify_history_calls(e.down_calls)
            else:verify_calls(e.down_calls,1+len(rec['own']['steps']))
            result['mc1']=dict(pack=PACK,kernel=FUSED,calls=e.down_calls)
        if block:result['causal_block']=64
        if hasattr(e,'gate_history'):
            from harpq.mistral_gate_history import FIT,check_calls
            check_calls(e.gate_history)
            result['development_gates']=dict(arm=a.development_gates,pack=FIT if a.development_gates=='fit' else MANIFEST,
                                            calls=e.gate_history)
        if replay:result['layer_replay']=[16,48]
        if fixed:result['fixed_bands']=dict(policy=fixed,slot_bytes=e.tmp.numel())
        if getattr(a,'mc1_selector',None):
            result['selector']=dict(policy=a.mc1_selector,slot_bytes=e.tmp.numel()*e.tmp.element_size())
        if placement:
            result.update(placement=placement,index=INDEX if rows is not None else None,
                gpu_allocator_cap=cap,gpu_allocated_peak=torch.cuda.max_memory_allocated(),
                host_cap=int((cg/"memory.max").read_text()),host_peak=int((cg/"memory.peak").read_text()),
                swap_cap=int((cg/"memory.swap.max").read_text()),memory_events=dict(
                    (k,int(v)) for k,v in (s.split() for s in (cg/"memory.events").read_text().splitlines())))
        if getattr(a,"host_study",False):
            result.update(host_study=True,threads=torch.get_num_threads(),host_kernel=sha256_file(a.host_down) if host_down else None)
            if result["threads"]!=8:raise ValueError("matched 8-thread study required")
        if e.queue:result["leaf_queue_kernel"]=sha256_file(a.leaf_queue)
        if e.micro:result["up_band_pages"]=8
        if getattr(e,'witness',None):
            result['quarter_capture' if getattr(a,'mc1_quarter_probe',False) else 'selector']=e.witness.save(a.out)
        if getattr(e,'boundary',None):result['boundary']=e.boundary.receipt()
        if getattr(e,'clamp',None):
            arm,key,plan=a.page_clamp;dest=a.out/'natural.bands'
            with dest.open('xb') as f:f.write(e.clamp.finish())
            result['page_clamp']=dict(phase=arm,panel=key,plan=sha256_file(Path(plan)),natural=sha256_file(dest))
        if admission is not None:result["host_admission"]=dict(gib=admission,scope=cg.name,total_gpu_cap_verified=False)
        if e.serial_exact:result["serial_exact"]=True
        if witness_path is not None:
            import ctypes
            # Before closing the actual model, KV, packet pools or CUDA context.
            result["client_witness"]=sha256_file(witness_path)
            if ctypes.CDLL(str(witness_path.resolve())).hq_client_witness():
                raise RuntimeError("live model CUDA client failed qualification")
        write(a.out/"result.json",result)
    finally:
        if rows is not None:rows.close()
        e.close()

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packs","shared","maps","fit","crc","wiki","play","out","group","kernel"):p.add_argument(k,type=Path)
    p.add_argument("budget");p.add_argument("mode");p.add_argument("rep",type=int)
    p.add_argument("--placement",choices=("row","full"));p.add_argument("--row-index",type=Path)
    p.add_argument("--mc1-down-kernel",type=Path)
    p.add_argument("--development-gates",choices=('control','fit'))
    p.add_argument("--mc1-selector",choices=('fixed-reload','fixed-retain','dynamic-retain'))
    p.add_argument("--mc1-rank-witness",action='store_true')
    p.add_argument("--mc1-quarter-probe",action='store_true')
    p.add_argument("--mc1-layer20",choices=('sham','exchange'))
    p.add_argument("--capture-down",action="store_true",help="untimed boundary capture; not a clock arm")
    p.add_argument("--host-down",type=Path);p.add_argument("--host-study",action="store_true")
    p.add_argument("--page-probe",action="store_true")
    p.add_argument("--ahead",action="store_true")
    p.add_argument("--leaf-queue",type=Path)
    p.add_argument("--micro",action="store_true")
    p.add_argument("--host-gib",type=int,choices=(2,4),help="explicit host-envelope study only")
    p.add_argument("--own-wire",action="store_true",help="receive prompt only, emit greedy tokens live")
    p.add_argument("--two-ready",choices=('paired','serial'))
    p.add_argument("--delay-second",action='store_true')
    p.add_argument("--mixed-position",action='store_true')
    p.add_argument("--pair-norm-probe",action="store_true")
    p.add_argument("--teacher64",action="store_true")
    p.add_argument("--causal-block64",action="store_true")
    p.add_argument("--layer-replay",action="store_true")
    p.add_argument("--physical-fixed-bands",choices=('reload','retain'))
    p.add_argument("--selector-panel",choices=('wiki','play'))
    p.add_argument("--free-rank-witness",action="store_true")
    p.add_argument("--page-clamp",nargs=3,metavar=('PHASE','PANEL','PLAN'))
    p.add_argument("--layer-prefill",action="store_true",help="one mandatory acquisition per prompt projection")
    p.add_argument("--serial-exact",action="store_true")
    p.add_argument("--client-mode",choices=("identity","cap"))
    p.add_argument("--client-library",type=Path)
    args=p.parse_args()
    with wsl.gpu_lock(os.environ["CUDA_VISIBLE_DEVICES"] if args.client_mode=="cap" else GPU):run(args)
