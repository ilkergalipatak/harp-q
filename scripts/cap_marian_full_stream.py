"""Full-score WMT capacity worker; record only actual GPU allocator denials."""
import argparse
import json
from pathlib import Path
import sys
import time

from audit_marian_bands import GPU, SEAL, read, require
from audit_marian_wmt_teacher import PANEL
from budget_scope import cgroup
from harpq.integrity import sha256_file
from harpq.marian_capacity import cap_schedule, fingerprint, validate_admission
from harpq.marian_encoder_host import HostRecords, POLICIES, visit_pattern
from harpq.marian_encoder_device import DeviceBlock, lower_schedule, mixed_trace
from harpq.marian_encoder_stream import layout, shapes
from harpq.marian_full_stream import ME1, META, WMT_VIEW, blind_sources
from marian_encoder_stage import checksum
from marian_full_stream import setup, translate


def enforce(torch,cap):
    c=torch.cuda;total=c.get_device_properties(0).total_memory;free=c.mem_get_info(0)[0]
    require(c.get_allocator_backend()=='native' and free>3<<30 and c.memory_allocated()==0,'unfit worker')
    c.set_per_process_memory_fraction(cap/total,0)
    limit=round(c.get_per_process_memory_fraction(0)*total);require(limit==cap,'limit not installed')
    sizes=[1<<20,cap+(1<<20),1<<20];out=[]
    start=c.memory_stats().get('num_ooms',0)
    for size in sizes:
        try:
            t=torch.empty(size,dtype=torch.uint8,device='cuda');del t
            out.append('ok')
        except torch.OutOfMemoryError:out.append('oom')
    ooms=c.memory_stats()['num_ooms']
    require(out==['ok','oom','ok'] and ooms-start==1,'failed cap proof')
    c.empty_cache();c.reset_peak_memory_stats()
    return dict(limit=limit,free_before=free,total=total,backend=c.get_allocator_backend(),
                probe=sizes,outcomes=out,probe_ooms=ooms-start),ooms


def run(a):
    import torch
    from transformers import MarianConfig
    from harpq import mixtral_wsl as wsl
    mixed=getattr(a,'one_gpu',False)
    lower=getattr(a,'lower_pair',False)
    tier_study=getattr(a,'host_tier',False) or mixed or lower
    mode,mib=('stream',336) if tier_study else cap_schedule(a.period)
    if lower:mib,mixed=lower_schedule(a.period)
    require(a.mode==mode and (not tier_study or a.period in range(3)),'wrong capacity period')
    require(lower or not mixed or a.period==0,'wrong retained block period')
    cg=cgroup(4);m=read(a.me1/'manifest.json',ME1);meta=read(a.out/'meta.json',META)
    seal=read(a.six/'core/seal.json',SEAL);config=a.me1/'config.json'
    view=read(a.wmt,WMT_VIEW);inputs=blind_sources(view['rows'])
    require(view['panel']==PANEL and sha256_file(config)==seal['config'],'wrong panel/model')
    cfg=MarianConfig.from_json_file(config);cfg._attn_implementation='eager'
    crc=checksum(a.lib);rows=[];at='setup';error=None;tied=None;tier=None;retained=0
    device=DeviceBlock() if mixed else None
    def mark(phase):
        nonlocal at
        if phase=='source':at='decode'
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);start=time.monotonic_ns()
        torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        proof,initial=enforce(torch,mib<<20)
        try:
            net,projs,tied,unpack=setup(a,mode,meta,seal,cfg)
            if tier_study:
                tier,retained=host_tier(torch,'bypass' if mixed or lower else POLICIES[a.period])
            for j,src in enumerate(inputs):
                at='source'
                row,flow=translate(net,projs,src,cfg,mode=='stream',a,m,crc,mark,tier,device)
                if tier is not None:
                    frame=m['records'][0]['file']
                    expected=mixed_trace(j,layout(shapes())[1],frame)[0] if mixed else visit_pattern(tier.policy,j,frame)
                    require(tier.events==expected,'wrong demand source')
                    flow['host']=tier.events;tier.events=[]
                rows.append(dict(id=view['rows'][j]['id'],sha=fingerprint(row),flow=flow,file_h2d=row['file_h2d']))
                if (j+1)%32==0:print('cap period',a.period,'sources',j+1,file=sys.stderr,flush=True)
            at='complete'
        except torch.OutOfMemoryError as exc:
            error=type(exc).__name__
        torch.cuda.synchronize()
        proof.update(error=error,at=at,free_after=torch.cuda.mem_get_info(0)[0],
                     run_ooms=torch.cuda.memory_stats()['num_ooms']-initial,
                     peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
        validate_admission(proof,mib<<20,len(rows),len(inputs));end=time.monotonic_ns()
    events=dict(l.split() for l in (cg/'memory.events').read_text().splitlines())
    require(events['oom']==events['oom_kill']=='0','host OOM')
    extra={} if tier is None else dict(policy=tier.policy,retained=retained,arenas=tier.arenas)
    if mixed or lower:extra['retained_block']=1 if mixed else None
    return dict(**extra,proof=proof,mode=mode,period=a.period,rows=rows,vocab=tied,scope=cg.name,
                meta=META,view=WMT_VIEW,me1=ME1,cap=int((cg/'memory.max').read_text()),
                swap=int((cg/'memory.swap.max').read_text()),host_peak=int((cg/'memory.peak').read_text()),
                gpu=GPU,idle=idle,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                begin=start,end=end,torch=torch.__version__,cuda=torch.version.cuda)


def host_tier(torch,policy):
    _,_,b=layout(shapes());slots=[];allocated=0
    if policy!='zero':
        raw=torch.empty(3*b+4095,dtype=torch.uint8,pin_memory=True)
        offset=(-raw.data_ptr())%4096;slots=list(raw[offset:offset+3*b].reshape(3,b).unbind())
        require(all(s.is_pinned() and not s.is_cuda and not s.data_ptr()%4096 for s in slots),'bad retained arena')
        allocated=raw.untyped_storage().nbytes()
    tier=HostRecords(policy,slots);tier.events=[];tier.arenas=[]
    return tier,allocated


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('resident','stream'))
    for k in ('six','me1','out','lib','unpack','wmt'):p.add_argument(k,type=Path)
    p.add_argument('period',type=int);p.add_argument('--host-tier',action='store_true');p.add_argument('--one-gpu',action='store_true')
    p.add_argument('--lower-pair',action='store_true')
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
