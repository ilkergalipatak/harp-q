"""Offline GPU 0 quality-only calibration; no timings inferred from these dense reads."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import silu
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS,names
from harpq.qlang import depth,layout
from harpq.qlayer import allocation,band_starts,layer_order,micro_choices,micro_pages,verdict
from harpq.qswap import MAP,PINS
from qgroup_study import CRC,GPU,MANIFEST,write
from qlang_model import Engine,attach_model,score_windows


class BandEngine(Engine):
    def linear(self,n,x,arm):
        i=int(n.split(".")[2])
        if not n.endswith(".up_proj"):
            if self.gate is not None:raise ValueError("stale gate")
            d=4 if n.endswith(".down_proj") and i in (1,24,29,30) else depth(n,"full")
            self.depths[n]=d
            y=self.apply(n,x,(d,))[d]
            if n.endswith(".gate_proj"):self.gate=(i,silu(y))
            return y
        if self.gate is None or self.gate[0]!=i:raise ValueError("gate/up order")
        g=self.gate[1];self.gate=None
        if arm=="probe":
            stages=(2,3) if i in self.lanes else (2,)
            self.depths[n]=max(stages);ys=self.apply(n,x,stages)
            if i in self.lanes:
                lane=self.lanes.index(i);sl=slice(32*lane,32*lane+32)
                ys[2][sl].copy_(ys[3][sl])
            return ys[2]
        size=self.sizes[i];stages={0:(2,),3584:(3,)}.get(size,(2,3))
        self.depths[n]=max(stages)
        if len(stages)==1:return self.apply(n,x,stages)[stages[0]]
        fixed=arm.startswith("static")
        mixed=arm in ('phase16','prompt16')
        if arm in ("micro","staticmicro") or mixed:
            p,s=self.maps[i];perm=torch.from_numpy(p.astype("i8")).cuda()
            if fixed or mixed:
                votes=np.zeros(3584);votes[s]=np.arange(len(s),0,-1)
                ix,nr=micro_choices(votes.reshape(448,8).sum(1))
                choices=np.broadcast_to(ix,(*g.shape[:2],59))
                ranges=int(nr)*g.shape[0]*g.shape[1]
            if mixed:
                from harpq.mc1_phase_policy import bands
                sl=slice(0,16) if arm=='prompt16' else slice(16,None)
                energy=torch.stack([w[sl].index_select(-1,perm).double().square().reshape(-1,448,32)
                                    .sum(-1) for w in g]).cpu().numpy()
                choices=bands(ix,energy,dynamic_prompt=arm=='prompt16')
                ranges=int(np.prod(choices.shape[:-1])+np.count_nonzero(np.diff(np.sort(choices,axis=-1))!=1))
            elif not fixed:
                energy=torch.stack([w.index_select(-1,perm).double().square().reshape(len(w),448,32)
                                    .sum(-1) for w in g]).cpu().numpy()
                choices,nr=micro_choices(energy);ranges=int(nr.sum())
                if getattr(self,'witness',None) is not None:
                    from harpq.selector_witness import rows_in_call
                    for t,j in rows_in_call(self.witness.sites,i,getattr(self,'witness_start',0),g.shape[1]):
                        self.witness.add(t,i,g[0,j],p,energy[0,j],choices[0,j])
            bits=np.zeros((*g.shape[:2],448),dtype=bool)
            np.put_along_axis(bits,choices,True,axis=-1)
            mask=torch.from_numpy(bits[...,np.argsort(p)//32]).cuda()
            src=votes if fixed or arm=='phase16' else (g[0,0].cpu().numpy().astype("f8")[p]**2).reshape(3584,4).sum(1)
            best=sorted(range(0,3584,8),key=lambda h:-src[h:h+8].sum())[:59]
            rows=np.sort(np.concatenate([p[4*h:4*h+32] for h in best]))
            if not np.array_equal(rows,np.flatnonzero(mask[0,0].cpu().numpy())):raise ValueError("micro reference")
            if arm=='phase16':
                # Check the actual W6 rows admitted at the first dynamic input, not a pure-run rank tape.
                sample=(g[0,16].cpu().numpy().astype('f8')[p]**2).reshape(448,32).sum(1)
                ranked=np.argsort(-sample,kind='stable')[:59]
                live_rows=np.sort(p.reshape(448,32)[ranked].ravel())
                if not np.array_equal(live_rows,np.flatnonzero(mask[0,16].cpu().numpy())):
                    raise ValueError('first adaptive position did not consume the live gate')
            if arm=='prompt16' and not np.array_equal(np.sort(p.reshape(448,32)[ix].ravel()),
                                                       np.flatnonzero(mask[0,16].cpu().numpy())):
                raise ValueError('first fixed continuation did not use calibration')
            if not fixed and getattr(self,'route_tape',None) is not None:
                forced=self.route_tape(i,choices)
                if forced is not None:
                    from harpq.mistral_cell_cross import original_mask
                    choices=forced;mask=torch.from_numpy(original_mask(choices,p)).cuda()
                    # Physical runs are computed on ascending band addresses, not ranking order.
                    ranges=int(np.prod(choices.shape[:-1])+np.count_nonzero(np.diff(np.sort(choices,axis=-1))!=1))
            self.selections[i]=dict(pages=int(np.prod(g.shape[:2]))*472,ranges=ranges,
                                    hash=sha256(choices.astype("<u2").tobytes()).hexdigest())
            if hasattr(self,'phase_hashes'):
                self.phase_hashes[i]=[sha256(v.astype('<u2').tobytes()).hexdigest()
                                      for v in (choices[:,:16],choices[:,16:])]
            if hasattr(self,"capture"):self.capture[i]=micro_pages(choices)
        elif size==472:
            mask=self.select(i,g,"static" if fixed else "dynamic",size)
        else:
            p,s=self.maps[i]
            if fixed:
                votes=np.zeros(3584);votes[s]=np.arange(len(s),0,-1)
                energy=np.broadcast_to(votes.reshape(14,256).sum(-1),(*g.shape[:2],14))
            else:
                perm=torch.from_numpy(p.astype("i8")).cuda()
                energy=torch.stack([w.index_select(-1,perm).double().square()
                                    .reshape(len(w),14,1024).sum(-1) for w in g]).cpu().numpy()
            starts=band_starts(energy,size)
            # Gather by inverse permutation to recover original output-channel order.
            bits=np.zeros((*starts.shape[:-1],14),dtype=bool)
            offsets=starts//256
            for j in range(3 if size==768 else 1):np.put_along_axis(bits,offsets+j,True,axis=-1)
            if not np.all(bits.sum(-1)*256==size):raise ValueError("band budget")
            mask=torch.from_numpy(bits[...,np.argsort(p)//1024]).cuda()
            # Independent one-token check in original channel coordinates. In particular,
            # indexing by p rather than its inverse can spend the right bytes on wrong rows.
            if fixed:page_energy=votes
            else:
                sample=g[0,0].cpu().numpy().astype("f8")
                page_energy=(sample[p]**2).reshape(3584,4).sum(1)
            width=768 if size==768 else 256
            candidates=range(0,3584-width+1,256)
            expected=sorted(candidates,key=lambda h:-page_energy[h:h+width].sum())[:size//width]
            rows=np.sort(np.concatenate([p[4*h:4*(h+width)] for h in expected]))
            if not np.array_equal(rows,np.flatnonzero(mask[0,0].cpu().numpy())):
                raise ValueError("selected original channels differ from independent reference")
            self.selections[i]=dict(pages=int(np.prod(g.shape[:2]))*size,
                                    hash=sha256(starts.astype("<u2").tobytes()).hexdigest())
        y=self.apply(n,x,stages);return torch.where(mask,y[3],y[2])


@torch.inference_mode()
def run(a):
    start=time.monotonic_ns()
    cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if sha256_file(a.crc)!=CRC:raise ValueError("CRC library")
    probe=a.job=="probe"
    split=a.job in ('prompt-choice','prompt-score')
    if split:
        from harpq.physical_cohort import prompt_pins,prompt_choices
        full,view,_=prompt_pins(a.prompt_cohort)
        if a.panel_pin!=(view if a.job=='prompt-choice' else full):raise ValueError('wrong prompt cohort')
    if probe and a.panel_pin!=PINS["fit"]:raise ValueError("probe must be training-only")
    ids=np.load(BytesIO(bound_bytes(a.panel,a.panel_pin,65536)),allow_pickle=False)
    if ids.shape!=(32 if probe else 64,16 if a.job=='prompt-choice' else 65) or ids.dtype!=np.int64:raise ValueError("IDs")
    m=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20));idx=m["matrices"]
    if m["format"]!="HQRA0001" or set(idx)!=names(True)[0] or m["shards"]!={k:list(v) for k,v in SHARDS.items()}:
        raise ValueError("manifest provenance")
    e=BandEngine(a.packs,idx,native_checksum(a.crc))
    with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as z:
        if z["p"].shape!=(32,14336) or z["s"].shape!=(32,924):raise ValueError("map shape")
        for i,(p,s) in enumerate(zip(z["p"],z["s"])):layout(p,s,14336,924);e.maps[i]=(p,s)
    net,state,order,_,_=attach_model(a.model,idx,e)
    result=dict(job=a.job,gpu=GPU,idle=idle,manifest=MANIFEST,map=MAP,panel=a.panel_pin,batches=[])

    def forward(arm,table):
        e.reset();e.depths={};state.prefix=arm;state.names.clear()
        width=min(table.shape[1],64)
        y=net(input_ids=torch.from_numpy(table[:,:width].copy()).cuda(),use_cache=False)
        if (state.names!=order or e.gate is not None or y.past_key_values is not None or
            y.logits.shape!=(len(table),width,32000) or e.read!=sum(sum(idx[n]["size"][:e.depths[n]]) for n in order)):
            raise ValueError("full graph, read or output mismatch")
        if not probe and (sum(e.sizes)!=15104 or any(e.selections[i]["pages"]!=len(table)*width*k
                for i,k in enumerate(e.sizes) if k not in (0,3584))):raise ValueError("selection accounting")
        window=(score_windows(y.logits[:,:table.shape[1]-1],table,per_target=True) if split
                else score_windows(y.logits,table))
        result["batches"].append(dict(arm=arm,calls=len(order),dense_file_bytes=e.read,selections=e.selections))
        print("completed",arm,flush=True)
        return window

    if probe:
        evidence=[];table=np.tile(ids,(4,1))
        for j in range(-1,8):
            e.lanes=[-1]*4 if j<0 else list(range(j*4,j*4+4))
            w=np.asarray(forward("probe",table)).reshape(4,32)
            if j<0:
                if not np.array_equal(w,np.broadcast_to(w[0],w.shape)):raise ValueError("different replicas")
                base=w[0].tolist()
            else:evidence.extend(w.tolist())
        result.update(control=base,probes=evidence,order=layer_order(base,evidence))
    elif split:
        e.sizes=[472]*32
        result['losses']={arm:forward(arm,ids) for arm in ('staticmicro','micro')}
        if a.job=='prompt-choice':
            result['fixed']=prompt_choices(result['losses']['micro'],result['losses']['staticmicro']).tolist()
        cg=cgroup(4)
        result['scope']=cg.name;result['host_peak']=int((cg/'memory.peak').read_text())
        result['interval']=[start,time.monotonic_ns()]
        result['boot']=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        result['prefix_proof']=a.prefix_proof
        if a.prompt_cohort!='dev':result['cohort']=a.prompt_cohort
        result['events']=(cg/'memory.events').read_text()
    elif a.job=="micro":
        e.sizes=[472]*32
        windows={arm:forward(arm,ids) for arm in ("staticmicro","dynamic472","micro")}
        result.update(windows=windows,verdict=verdict(windows["micro"],windows["staticmicro"],windows["dynamic472"]))
    else:
        fit=json.loads(bound_bytes(a.fit,a.fit_pin,1<<20))
        ranks=layer_order(fit["control"],fit["probes"])
        if (fit["job"],fit["panel"],fit["map"],fit["manifest"],fit["order"])!=("probe",PINS["fit"],MAP,MANIFEST,ranks):
            raise ValueError("fit binding")
        windows={}
        for arm in ("dynamic472","staticfocus","spread","focus","staticspread","static472"):
            kind=arm.removeprefix("static")
            e.sizes=[472]*32 if arm.endswith("472") else allocation(ranks,kind)
            windows[arm]=forward(arm,ids)
        result.update(fit=a.fit_pin,windows=windows,verdicts={k:verdict(windows[k],windows["static"+k],
                     windows["dynamic472"]) for k in ("focus","spread")})
    write(a.out/"result.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("job",choices=("probe","screen","micro","prompt-choice","prompt-score"))
    for k in ("panel","model","packs","crc","maps","fit"):p.add_argument(k,type=Path)
    p.add_argument("panel_pin");p.add_argument("fit_pin");p.add_argument("out",type=Path)
    p.add_argument("--prefix-proof")
    p.add_argument("--prompt-cohort",choices=('dev','wiki','play'),default='dev')
    with wsl.gpu_lock(GPU):run(p.parse_args())
