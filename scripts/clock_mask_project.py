"""Matched CUDA copy+projection clocks of seven already qualified Mistral operators."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import platform
import subprocess
import time
import numpy as np

from qualify_mask_project import (GPU,LIB,SCREEN,Operators,arguments,audit as admission,
                                  prepare,read,require,roster,sources,verify_admission)
from harpq.down_transport import clock_order,paired_sums,project_rounds
from harpq.integrity import sha256_file
from harpq.mask_base import MaskBaseCodec

QUAL='3d90a9005babd87331ae259cbaf13f570b0c30c057073b2526525f017d1436a0'
PINS=('94e4374dd216055b6ad00451d862c93e843ccbc90569d1325cdc6583632370a7',
      'ae090555071af59c021bc418b04619c5d2c00d1b31e110ef724d95e6e59e7b10')


def matrix(op,inputs,dep,expected,cap):
    import torch
    r,c,parts,cell,pages,slot,wire,x=inputs
    def pinned(data):
        t=torch.empty(data.shape,dtype=torch.from_numpy(data).dtype,pin_memory=True)
        t.numpy()[:]=data
        return t
    tails=parts[1:2 if dep==5 else dep]
    hosts={v:pinned(np.concatenate([b,*tails])) for v,b in [('raw',parts[0]),('wire',wire)]}
    dev={v:torch.empty_like(h,device='cuda') for v,h in hosts.items()}
    hp=pinned(pages) if dep==5 else None
    gp=torch.empty_like(hp,device='cuda') if dep==5 else None
    gs=torch.from_numpy(slot).cuda() if dep==5 else None
    gx=torch.from_numpy(x).cuda();gy=torch.empty(r,device='cuda',dtype=torch.float32)
    stream=torch.cuda.current_stream()
    start,split,end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    def arm(v):
        gy.fill_(float('nan'));stream.synchronize()
        start.record(stream)
        dev[v].copy_(hosts[v],non_blocking=True)
        if hp is not None:gp.copy_(hp,non_blocking=True)
        split.record(stream)
        op.launch(v=='wire',dev[v],len(wire),int(wire[0]),gp,gs,gx,gy,r,c,dep,cell,stream.cuda_stream)
        end.record(stream);end.synchronize()
        copy,total=[round(1e6*start.elapsed_time(ev)) for ev in (split,end)]
        digest=sha256(gy.cpu().numpy()).hexdigest()
        bill=dev[v].numel()+(0 if hp is None else hp.numel())
        require(bill==expected[v]+expected['pages'] and digest==expected['digest'] and 0<copy<total)
        return [v,bill,digest,copy,total]
    for v in clock_order(cap,0):arm(v)
    return [[arm(v) for v in clock_order(cap,i)] for i in range(4)]


def run(a,groups,cert):
    import torch
    from budget_scope import cgroup
    from harpq import mixtral_wsl as wsl
    from harpq.mistral_packing import native_checksum
    from screen_k_attest import CRC
    cg=cgroup(a.cap);plan,rows,ids=roster(a,groups,a.cap)
    require(plan==cert['plan'] and sha256_file(a.crc)==CRC and
            sha256_file(a.mask/'host.so')==read(a.mask/'verified.json',SCREEN)['lib'])
    crc=native_checksum(a.crc);codec=MaskBaseCodec(a.mask/'host.so');records={}
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
        driver=subprocess.check_output([wsl.WINDOWS_SMI,'-i',GPU,'--query-gpu=driver_version',
            '--format=csv,noheader'],text=True,timeout=10).strip()
        require(driver and all(s.isdigit() for s in driver.split('.')))
        op=Operators(a);begin=time.monotonic_ns()
        for n,dep in plan.items():
            records[n]=matrix(op,prepare(a,groups,n,rows[n],ids,crc,codec),dep,cert['records'][n][str(dep)],a.cap)
        end=time.monotonic_ns();peak=torch.cuda.max_memory_reserved()
    events=dict(row.split() for row in (cg/'memory.events').read_text().splitlines())
    require(events['oom']==events['oom_kill']=='0')
    return dict(qualified=QUAL,lib=LIB,gpu=GPU,idle=idle,cap=a.cap,scope=cg.name,swap=0,begin=begin,end=end,
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),records=records,plan=plan,
                reserved=peak,host_peak=int((cg/'memory.peak').read_text()),
                platform=[driver,torch.version.cuda,torch.__version__,platform.release()])


def audit(a,cert):
    caps={};prev=None
    for g,pin in zip((2,4),a.pins,strict=True):
        s=read(a.study/f'cap-{g}.json',pin);verify_admission(GPU,s['idle'])
        require((s['lib'],s['qualified'],s['gpu'],s['cap'],s['swap'])==(LIB,QUAL,GPU,g,0)
                and set(s['records'])==set(s['plan']) and s['plan']==cert['plan']
                and s['begin']<s['end'] and s['scope'].startswith('run-') and 0<s['host_peak']<=g<<30
                and s['reserved']>0 and len(s['platform'])==4 and all(s['platform'])
                and (prev is None or (s['platform']==prev['platform'] and s['boot']==prev['boot']
                     and s['scope']!=prev['scope'] and s['begin']>=prev['end'])))
        rows={};bill=dict(raw=0,wire=0)
        for n,v in s['records'].items():
            expected=cert['records'][n][str(s['plan'][n])]
            rows[n]=project_rounds(v,expected,g)
            for arm in bill:bill[arm]+=expected[arm]+expected['pages']
        caps[g]=dict(pin=pin,host_peak=s['host_peak'],reserved=s['reserved'],bytes=bill,**paired_sums(rows,g))
        prev=s
    return dict(qualified=QUAL,platform=prev['platform'],caps=caps,advance=all(v['advance'] for v in caps.values()))


if __name__=='__main__':
    a=arguments();groups=sources(a.anchor,a.group,a.mc1)
    cert=admission(SimpleNamespace(mask=a.mask,study=a.mask/'fused-v1',pins=PINS),groups)
    require(cert==read(a.mask/'fused-v1/verified.json',QUAL))
    print(json.dumps(run(a,groups,cert) if a.cmd=='run' else audit(a,cert),sort_keys=True,allow_nan=False))
