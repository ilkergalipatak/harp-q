"""Stage only the requested down leaves for a complete 32-layer Mistral on one GPU."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from anchor_device import CellFused,attach_shared
from audit_qcompact import LIB
from audit_qscan import LIB as QUEUE
from budget_scope import cgroup,save,read_bytes
from harpq import mixtral_wsl as wsl
from harpq.anchor_residency import sizes
from harpq.down_fallback import geometry,wire,unwire
from harpq.down_generation import MixedReader,load_down,PACK,FUSED
from harpq.fallback_history import depth,extents,union_copies
from harpq.stream_transfer import ARMS as DEV_ARMS
from harpq.rank_overlap_clock import validate_mode
from harpq.rank_budget import FREE,validate_budget,step_ids
from harpq.sidecar_admission import decode_events,decode_side,lower_only,replay_id
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mc1_band_device import leaf_wire
from harpq.mc1_band_file import fetch
from harpq.mc1_band_queue_receipts import ranges
from harpq.mc1_prefill_union import group_wire,union_ids
from harpq.micro_prefill import position_queue
from harpq.mistral_cell_pack import wire_name
from harpq.qresident import DirectRow,INDEX,NAME,ROWS
from harpq.qscan import check_queue
from harpq.qsmall import admission_limits
from mc1_band_device import BandGEMV
from qcompact_device import Packed
from qcompact_oracle import setup
from qualify_down_fallback import TABLE,GPU

KERNEL='132bca150bd6b01eb4b2dac862a9963d73d970a9212ccb8e6ba694cb9c19a7f7'
RING='116e2afd504abe317d17b13b9ed04b68e99d29a7478741b697ad0f7e11c56c3e'


class Streaming(Packed):
    def configure_reader(self,a,idx,gc,rc,reader_args):
        self.cells=load_down(a.packs,idx);self.mats.update(self.cells)
        self.baseplan={n:depth(n) for n in idx};reader_args['reader_type']=MixedReader
        if (gc,rc)!=admission_limits(a.host_gib)[:2]:raise ValueError('wrong slot cap')
        return gc-(8<<20),rc-(8<<20)

    def __init__(self,a,idx,layers,maps):
        super().__init__(a,idx,layers,maps)
        self.rank_host=None;self.rank_pending=False
        if a.early_down_rank:
            self.rank_host=torch.empty(112,dtype=torch.int64,pin_memory=True)
            self.rank_ready=torch.cuda.Event();self.tickets=[]
        self.side=a.leaves
        self.allow_absent=a.first_token_admission=='selected' or a.decode_window is not None
        self.capture_gap=a.capture_gap;self.gap_arrays={}
        cat=json.loads(bound_bytes(self.side/'catalog.json',a.catalog,65536))
        if cat['pack']!=PACK or set(cat['matrices'])!=set(self.cells):raise ValueError('sidecar scope')
        self.headers=cat['matrices'];self.calls=[]
        for n,m in self.cells.items():
            d=depth(n)
            if (self.headers[n]['depth']!=d+1 or (a.packs/f'{wire_name(n)}.{d}').exists() or
                any(not (a.packs/f'{wire_name(n)}.{j}').is_file() for j in range(d))):raise ValueError('upper visible or parent missing')
        self.trial=a.mode_name in ('decode-serial','decode-queue')
        self.spot=a.mode_name in (*DEV_ARMS,FREE);self.native=[]
        self.joint=a.mode_name=='learned-prompt-union' or self.trial or self.spot;self.groups=[]
        self.ring=None;self.phases=[]
        if a.mode_name=='decode-queue' or self.spot:
            from harpq.mc1_band_uring import Ring
            if sha256_file(a.down_ring)!=RING:raise ValueError('unqualified ring')
            self.ring=Ring(a.down_ring,64)
        if a.mode_name=='dev-ordinary' and a.table.exists():raise ValueError('learned table visible to control')
        learned=a.mode_name not in ('ordinary','dev-ordinary')
        t=bound_bytes(a.table,TABLE,4096) if learned else wire({d:geometry(d)[0] for d in (2,3)})
        unwire(t);self.table_hash=sha256(t).hexdigest()
        src=torch.empty(4096,dtype=torch.uint8,pin_memory=True);src.numpy()[:]=np.frombuffer(t,'u1')
        self.band=BandGEMV(a.band,src.cuda());self.staging=torch.empty(4096+112*65536,dtype=torch.uint8,pin_memory=True)
        self.buf=torch.empty(4096+(224 if self.joint else 112)*65536,dtype=torch.uint8,device='cuda')
        self.fence=torch.cuda.Event();self.live=False

    def grouped(self,n,x,p,spec,i,d):
        if x.shape!=(1,16,14336):raise ValueError('only co-ready prompt positions')
        ranks=[v.double().square().reshape(224,64).sum(-1).argsort(descending=True,stable=True)[:112].cpu().tolist()
               for v in x[0]]
        ordered=[sorted(r) for r in ranks];ids=union_ids(ordered,224)
        bodies,reads=fetch(self.side/(n+'.mbl1'),spec,self.headers[n]['header'],ids,direct=True,checksum=self.crc)
        if lower_only(self.allow_absent,bodies,reads):
            # No upper file in the request namespace. Compute with the already
            # authenticated lower prefix and its learned missing-band table.
            ys=[]
            for j,v in enumerate(x[0]):
                ys.append(self.band(p,self.buf[:0],v.contiguous(),4096,14336,d+1))
                self.calls.append((i,j,ranks[j]))
            out=torch.stack(ys)[None]
            self.groups.append(dict(layer=i,reads=[],copies=[],absent=True))
            if self.capture_gap:
                self.gap_arrays['x'+str(i)]=x[0].cpu().numpy()
                self.gap_arrays['y'+str(i)]=out[0].cpu().numpy()
            return out
        if set(bodies)!=set(ids) or reads!=[(0,12288),*map(tuple,ranges(ids))]:raise ValueError('group I/O')
        wire=memoryview(group_wire(bodies,ordered,4096,14336));del bodies
        if len(wire)!=16*4096+len(ids)*65536:raise ValueError('group wire')
        used=self.buf[:4096+len(ids)*65536];copies=[]
        def copy(src,dst,size):
            if self.live:self.fence.synchronize()
            self.staging[:size].numpy()[:]=np.frombuffer(wire[src:src+size],'u1')
            used[dst:dst+size].copy_(self.staging[:size],non_blocking=True)
            self.fence.record();self.live=True;copies.append([src,dst,size])
        for off,size in union_copies(len(ids)):copy(16*4096+off,4096+off,size)
        ys=[]
        for j,v in enumerate(x[0]):
            # One stream: replacing the map cannot overtake the preceding row's GEMV.
            copy(j*4096,0,4096);ys.append(self.band(p,used,v.contiguous(),4096,14336,d+1))
            self.calls.append((i,j,ranks[j]))
        self.groups.append(dict(layer=i,reads=reads,copies=copies))
        return torch.stack(ys)[None]

    @staticmethod
    def rank(v):
        return v.double().square().reshape(224,64).sum(-1).argsort(descending=True,stable=True)[:112]

    def linear(self,n,x,prefix):
        if n not in self.cells:return super().linear(n,x,prefix)
        if self.gate is not None or x.ndim!=3 or x.shape[0]!=1:raise ValueError('invalid down call')
        i=int(n.split('.')[2]);m=self.cells[n];early=self.rank_host is not None and x.shape[1]==1
        if early:
            if self.rank_pending:raise RuntimeError('rank slot still in use')
            started=time.monotonic_ns()
            self.rank_host.copy_(self.rank(x[0,0]),non_blocking=True);self.rank_ready.record()
            self.rank_pending=True;issued=time.monotonic_ns()
        p,d=self.base.acquire(n,x,self.baseplan)
        if early:
            returned=time.monotonic_ns();ready=self.rank_ready.query()
            self.rank_ready.synchronize();self.rank_pending=False;ids=self.rank_host.tolist()
            self.tickets.append([i,started,issued,returned,ready,time.monotonic_ns()])
        if d!=depth(n) or any((n,j,m['sha'][j]) not in self.base.reader.receipts for j in range(d)):
            raise ValueError('unverified down prefix')
        spec=(n,4096,14336,d+1,m['sha'][:d+1]);ys=[]
        if self.joint and x.shape[1]==16:return self.grouped(n,x,p,spec,i,d)
        for j,v in enumerate(x[0]):
            if not early:ids=self.rank(v).cpu().tolist()
            phase={} if self.trial else None
            bodies,reads=fetch(self.side/(n+'.mbl1'),spec,self.headers[n]['header'],ids,direct=True,
                               checksum=self.crc,phase=phase,read_many=self.ring.read if self.ring else None)
            if lower_only(self.allow_absent,bodies,reads) and self.spot and x.shape[1]==1:
                value=self.band(p,self.buf[:0],v.contiguous(),4096,14336,d+1)
                ys.append(value);self.native.append(None);self.calls.append((i,j,ids,0,0,0))
                if self.capture_gap:
                    key=f'{self.position}_{i}';self.gap_arrays['x'+key]=v.cpu().numpy()
                    self.gap_arrays['y'+key]=value.cpu().numpy()
                continue
            if reads!=extents(ids) or set(bodies)!=set(ids):raise ValueError('unexpected down-body read')
            if self.trial:pack_start=time.monotonic_ns()
            b=leaf_wire(bodies,4096,14336)
            if len(b)!=self.staging.numel():raise ValueError('wrong packed upload')
            if self.live:self.fence.synchronize()
            self.staging.numpy()[:]=np.frombuffer(b,'u1');dst=self.buf[:len(b)]
            if self.trial:
                phase['packing']=time.monotonic_ns()-pack_start
                ev=[torch.cuda.Event(enable_timing=True) for _ in range(4)];ev[0].record()
            dst.copy_(self.staging,non_blocking=True)
            self.fence.record();self.live=True
            if self.trial:ev[1].record();ev[2].record()
            ys.append(self.band(p,dst,v.contiguous(),4096,14336,d+1))
            if self.trial:
                ev[3].record();self.phases.append((i,phase,ev,self.ring.last if self.ring else None))
            if self.spot:self.native.append(self.ring.last)
            self.calls.append((i,j,ids,len(reads),sum(z for _,z in reads),len(b)))
        return torch.stack(ys)[None]

    def close(self):
        if self.rank_pending:self.rank_ready.synchronize()
        if self.live:self.fence.synchronize()
        if self.ring:self.ring.close()
        super().close()


class FullUpper(Packed):
    """Same cache envelopes, no visibility of sparse down sidecars or learned table."""
    def configure_reader(self,a,idx,gc,rc,reader_args):
        self.cells=load_down(a.packs,idx);self.mats.update(self.cells)
        self.baseplan={n:depth(n,full=True) for n in idx};reader_args['reader_type']=MixedReader
        if (gc,rc)!=admission_limits(a.host_gib)[:2] or a.table.exists() or (a.leaves/'catalog.json').exists():
            raise ValueError('full baseline must not see fallback data')
        self.fullop=CellFused(a.band);self.table_hash=None
        return gc-(8<<20),rc-(8<<20)

    def linear(self,n,x,prefix):
        if n not in self.cells:return super().linear(n,x,prefix)
        buf,d=self.base.acquire(n,x,self.baseplan)
        if self.gate is not None or d!=depth(n,full=True):raise ValueError('full-control down prefix')
        return self.fullop(buf,x,4096,14336,d)


@torch.inference_mode()
def run(a):
    if a.ram_parent_lib and (a.mode_name!='dev-learned' or not a.early_down_rank or a.decode_window or
                            a.first_token_admission or a.projection_clock):raise ValueError('wrong RAM-parent worker')
    if a.repair_window and a.decode_window is None:raise ValueError('repair requires the decode-window study')
    if a.first_token_admission and a.mode_name!='learned-prompt-union':raise ValueError('first-token mode requires grouped prompt')
    if a.decode_window is not None and (a.mode_name!=FREE or not a.early_down_rank or a.host_gib!=2 or
            a.first_token_admission or a.projection_clock):raise ValueError('wrong decode window mode')
    validate_mode(a.early_down_rank,[a.mode_name],a.projection_clock)
    validate_budget(a.host_gib,[a.mode_name])
    a.micro=True;a.mode='scan';a.budget='small';a.placement='row'
    full=a.mode_name in ('full','decode-full');kernel=FUSED if full else KERNEL
    trial=a.mode_name.startswith('decode-');begin=time.monotonic_ns()
    spot=a.mode_name in (*DEV_ARMS,FREE)
    if [sha256_file(f) for f in (a.band,a.kernel,a.leaf_queue)]!=[kernel,LIB,QUEUE]:raise ValueError('kernels')
    ids=list(map(int,sys.stdin.read(512).split()))
    joint=a.mode_name=='learned-prompt-union'
    if len(ids)!=(24 if trial else 16 if joint or a.mode_name==FREE else 64) or min(ids)<0 or max(ids)>=32000:raise ValueError('input count or ID')
    idle,layers,idx,maps=setup(a);cg=cgroup(a.host_gib);cap=admission_limits(a.host_gib)[2]
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    e=(FullUpper if full else Streaming)(a,idx,layers,maps);rows=DirectRow(a.shared/NAME,bound_bytes(a.row_index,INDEX,ROWS*32))
    try:
        clocks=None
        host=None
        if a.ram_parent_lib:
            from ram_parent_device import RamParents
            host=RamParents(e.base,a.ram_parent_lib)
        if a.projection_clock:
            if a.mode_name not in ('decode-queue','decode-full'):raise ValueError('clock requires Q or F')
            from harpq.projection_clock import attach
            clocks=attach(e)
        net,state,order,shfile,shdevice=attach_shared(a.shared,idx,e,stream_input=True)
        cache=DynamicCache();e.reset();logs=[];ranks=[];down=[];pred=[];fed=[];steps=[]
        events=decode_events(a.repair_window) if a.decode_window is not None else [
            (s,False) for s in ([0] if joint else [0,*range(16,24 if trial else 64 if spot else 68)])]
        repair_steps=[];repair_arrays={}
        for start,replaying in events:
            if a.decode_window is not None:
                e.position=start;e.side=a.leaves if replaying else decode_side(a.leaves,a.decode_window,start)
            if replaying and start==17:
                before_kv=[v.data_ptr() for v in (*cache.key_cache,*cache.value_cache)]
                if cache.get_seq_length()!=19:raise ValueError('wrong pre-repair KV')
                cache.crop(17)
                if (len(before_kv)!=64 or cache.get_seq_length()!=17 or
                    any(not v.is_cuda or v.shape!=(1,8,17,128) or v.data_ptr()!=ptr for ptr,v in
                        zip(before_kv,(*cache.key_cache,*cache.value_cache),strict=True))):raise ValueError('lost KV prefix')
            count=16 if not start else 1;tokens=replay_id(fed,start) if replaying else step_ids(a.mode_name,ids,pred,start)
            e.begin();e.calls=[];e.prompt_block=16 if not start else False
            if clocks is not None:clocks.clear()
            state.prefix=e.baseplan;state.names.clear();before=rows.bytes;io0=read_bytes();tick=time.monotonic_ns()
            words=np.frombuffer(b''.join(rows.read(t) for t in tokens),'<u2').copy()
            x=torch.from_numpy(words).view(torch.bfloat16).cuda()
            y=net(inputs_embeds=x.float().reshape(1,count,4096),past_key_values=cache,use_cache=True)
            logits=y.logits[0].cpu().numpy();elapsed=time.monotonic_ns()-tick
            if (y.past_key_values is not cache or state.names!=order or len(order)!=224 or
                [k for k,*_ in e.base.history]!=order or e.gate is not None or
                len(cache.key_cache)!=32 or len(cache.value_cache)!=32 or
                any(not z.is_cuda or z.shape!=(1,8,start+count,128) for z in (*cache.key_cache,*cache.value_cache)) or
                logits.shape!=(count,32000) or not np.isfinite(logits).all()):raise ValueError('incomplete forward')
            if a.first_token_admission:
                emitted=int(logits[-1].argmax());emit_ns=time.monotonic_ns()
                print('HARPQ_FIRST_ID',emitted,flush=True)
            for (n,d,f,h),tier in zip(e.base.history,e.base.sources,strict=True):
                level=depth(n,full=full);nf,nh=sizes(e.mats[n],level);want=e.base.slots.get(n,('disk',))[0] if start else 'disk'
                local=bool(host and start and n in host.names)
                if tier!=want or (d,f,h)!=(level,nf*(tier=='disk'),nh*(tier!='gpu' and not local)):raise ValueError('base placement')
            up=np.stack([np.asarray(e.ranked[i]).reshape(count,472) for i in range(32)],axis=1)
            for j in range(count):check_queue(up[j],position_queue(e.queue_bills,32,count,j))
            if full:
                if e.calls:raise ValueError('unexpected down residual request')
                down.append(np.empty((count,32,0),'<u2'))
            else:
                if [(i,j) for i,j,*_ in e.calls]!=[(i,j) for i in range(32) for j in range(count)]:raise ValueError('down order')
                down.append(np.array([z[2] for z in e.calls],'<u2').reshape(32,count,112).transpose(1,0,2))
            grouped=joint or ((trial or spot) and not full and not start)
            steps.append(dict(start=start,count=count,kv=start+count,ns=elapsed,guest=read_bytes()-io0,
                row=rows.bytes-before,base=e.base.history.copy(),sources=e.base.sources.copy(),up=e.queue_bills,
                down=[] if grouped else [z[3:] for z in e.calls]))
            if clocks is not None:
                steps[-1].update(projection_clock=clocks.copy(),host_bounds=[tick,tick+elapsed])
            if grouped:steps[-1].update(groups=e.groups,staging=[e.staging.numel(),e.buf.numel()])
            if spot and start:steps[-1]['native']=e.native;e.native=[]
            if host:
                if set(host.valid)!=host.names or {v[0] for v in host.calls}!=(host.names if start else set()):
                    raise ValueError('incomplete RAM parent calls')
                steps[-1]['host_dot']=host.calls;host.calls=[]
            if a.early_down_rank and start:
                steps[-1].update(tickets=e.tickets,bounds=[tick,tick+elapsed]);e.tickets=[]
            if trial and not full and start:
                steps[-1]['phases']=[[i,phase,ev[0].elapsed_time(ev[1]),ev[2].elapsed_time(ev[3]),receipt]
                                     for i,phase,ev,receipt in e.phases];e.phases.clear()
            if replaying:
                repair_steps.append(steps.pop())
                for tag,v in [('logits',logits),('up',up),('down',down.pop())]:repair_arrays[f'{tag}{start}']=v.copy()
                continue
            fed.extend(tokens);pred.extend(logits.argmax(1).tolist());logs.append(logits.copy());ranks.append(up)
            if a.decode_window is not None:
                print('HARPQ_DECODE_ID',start,pred[-1],start+count,sha256(logits.tobytes()).hexdigest(),flush=True)
            if not start or start%8==0:print('positions',start+count,flush=True)
        data=a.out/'outputs.npz'
        with data.open('xb') as f:np.savez_compressed(f,logits=np.concatenate(logs),up=np.concatenate(ranks),down=np.concatenate(down))
        events=dict(z.split() for z in (cg/'memory.events').read_text().splitlines())
        record=dict(arm=a.mode_name,steps=steps,inputs=fed,predictions=pred,out=sha256_file(data),
            gpu=GPU,idle=idle,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),scope=cg.name,
            host_limit=int((cg/'memory.max').read_text()),swap_limit=int((cg/'memory.swap.max').read_text()),
            allocator_limit=cap,host_peak=int((cg/'memory.peak').read_text()),events=events,peak=torch.cuda.max_memory_reserved(),
            pool={k:v.numel() for k,v in e.base.pools.items()},shared_file=shfile,shared_device=shdevice,
            table=e.table_hash,table_h2d=0 if full else 4096,catalog=None if full else a.catalog,kernel=kernel,slots=e.base.slots)
        if record['peak']>cap or record['host_peak']>a.host_gib<<30 or any(events[k]!='0' for k in ('oom','oom_kill')):raise ValueError('memory cap')
        if trial or spot:record.update(begin=begin,end=time.monotonic_ns(),ring=RING if spot or a.mode_name=='decode-queue' else None)
        if a.early_down_rank:
            record.update(rank_schedule='same-input-before-base',rank_pinned_bytes=e.rank_host.numel()*e.rank_host.element_size())
        if host:record.update(host_admission=host.valid,host_lib=sha256_file(a.ram_parent_lib))
        if a.first_token_admission:
            record.update(begin=begin,emit=emit_ns,end=time.monotonic_ns(),first_id=emitted)
        if a.capture_gap:
            with (a.out/'gap.npz').open('xb') as f:np.savez(f,**e.gap_arrays)
            record['gap']=sha256_file(a.out/'gap.npz')
        if a.repair_window:
            with (a.out/'repair.npz').open('xb') as f:np.savez_compressed(f,**repair_arrays)
            record.update(repair=sha256_file(a.out/'repair.npz'),repair_steps=repair_steps,cropped=[19,17,64])
        save(a.out/'result.json',record)
    finally:rows.close();e.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode_name',choices=('ordinary','learned','full','learned-prompt-union','decode-serial','decode-queue','decode-full',*DEV_ARMS,FREE))
    p.add_argument('--host-gib',type=int,choices=(2,4),default=2)
    for k in ('packs','shared','maps','fit','group','row_index','leaf_queue','crc','kernel','band','leaves','table','out'):
        p.add_argument(k,type=Path)
    p.add_argument('catalog');p.add_argument('--down-ring',type=Path);p.add_argument('--projection-clock',action='store_true')
    p.add_argument('--first-token-admission',choices=('whole','selected'));p.add_argument('--capture-gap',action='store_true')
    p.add_argument('--decode-window',type=Path)
    p.add_argument('--repair-window',action='store_true')
    p.add_argument('--ram-parent-lib',type=Path)
    p.add_argument('--early-down-rank',action='store_true');a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
