"""Pinned, single-stream H2D vs H2D+inflate of exactly seven qualified real bases."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import platform
import subprocess
import time
import numpy as np

from qualify_base_inflate import GPU,LIB,Device,audit as admission,cases,read,require,sources,stage_upload,verify_admission
from harpq.down_transport import clock_order,paired_sums
from harpq.integrity import sha256_file

QUAL='91d66d3087bbbecc14fb4729940d46aba2a4d755c00ab16b86c479d88a522cef'
PINS=('6b8346f2060222bdfa82df1e023a6bf5e85d6915f6a9139cfc808410c47b2633',
      '2195a3318fad5f0180dd9de09ed4d905f1dea276f9910c85741605b12b0762a0')


def matrix(op,plain,expected,cap):
    import torch
    blob,offs=stage_upload(plain);require(len(blob)==expected['record_h2d'] and 4*len(offs)==expected['offset_h2d'])
    def pinned(x):
        h=torch.empty(x.shape,dtype=torch.from_numpy(x).dtype,pin_memory=True);h.numpy()[:]=x
        return h
    h,b,o=pinned(plain),pinned(np.frombuffer(blob,'u1')),pinned(np.asarray(offs,dtype='<i4'))
    out,wire,offsets=[torch.empty_like(z,device='cuda') for z in (h,b,o)]
    status=torch.empty(len(offs)-1,dtype=torch.int32,device='cuda');stream=torch.cuda.current_stream()
    start,split,end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    def arm(v):
        out.fill_(0xa5);status.zero_();stream.synchronize()
        start.record(stream)
        if v=='raw':
            out.copy_(h,non_blocking=True);split.record(stream);done=split
        else:
            wire.copy_(b,non_blocking=True);offsets.copy_(o,non_blocking=True);split.record(stream)
            require(op.op(wire.data_ptr(),wire.numel(),offsets.data_ptr(),out.data_ptr(),out.numel(),
                          status.data_ptr(),stream.cuda_stream)==0)
            end.record(stream);done=end
        done.synchronize()
        span=[round(1e6*start.elapsed_time(ev)) for ev in (split,done)]
        require(sha256(out.cpu().numpy()).hexdigest()==expected['device_sha'] and
                (v=='raw' or status.cpu().tolist()==[1]*status.numel()))
        return [v,*span]
    for v in clock_order(cap,0):arm(v)
    return [[arm(v) for v in clock_order(cap,i)] for i in range(4)]


def run(a,groups,cert):
    import torch
    from budget_scope import cgroup
    from harpq import mixtral_wsl as wsl
    from harpq.anchor_native import CompactReader
    from harpq.mistral_cell_reader import CellReader
    from harpq.mistral_packing import native_checksum
    from screen_k_attest import CRC
    cg=cgroup(a.cap);require(sha256_file(a.crc)==CRC)
    crc=native_checksum(a.crc);out={};sel,_,_=cases(a.base,groups,a.cap)
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);begin=time.monotonic_ns()
        driver=subprocess.check_output([wsl.WINDOWS_SMI,'-i',GPU,'--query-gpu=driver_version',
            '--format=csv,noheader'],text=True,timeout=10).strip()
        require(driver and all(piece.isdigit() for piece in driver.split('.')))
        op=Device(a.lib)
        for n in sel:
            root,idx,mc1=next(v for v in groups if n in v[1]);m=idx[n];rec=cert['records'][n]
            plain=np.empty(rec['size'],'u1');rd=(CellReader if mc1 else CompactReader)(root,{n:m},checksum=crc)
            try:require(rd.load(n,1,plain)==(1,m['size'][0],len(plain)))
            finally:rd.close()
            require(sha256(plain).hexdigest()==rec['device_sha'])
            out[n]=matrix(op,plain,rec,a.cap)
        end=time.monotonic_ns();peak=torch.cuda.max_memory_reserved()
    events=dict(row.split() for row in (cg/'memory.events').read_text().splitlines())
    require(events['oom']==events['oom_kill']=='0')
    return dict(qualified=QUAL,lib=LIB,gpu=GPU,idle=idle,cap=a.cap,scope=cg.name,swap=0,begin=begin,end=end,
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),rows=out,torch_reserved=peak,
                host_peak=int((cg/'memory.peak').read_text()),platform=[driver,torch.version.cuda,torch.__version__,platform.release()])


def audit(a,cert):
    results={};prev=None;sums={}
    for k,p in enumerate(a.pins,1):
        g=2*k;s=read(a.study/f'cap-{g}.json',p);verify_admission(GPU,s['idle'])
        require((s['lib'],s['qualified'],s['gpu'],s['cap'],s['swap'])==(LIB,QUAL,GPU,g,0) and
                set(s['rows'])==set(cert['records']) and s['begin']<s['end'] and s['scope'].startswith('run-')
                and 0<s['host_peak']<=g<<30 and s['torch_reserved']>0 and all(s['platform'])
                and (prev is None or (s['platform']==prev['platform'] and s['boot']==prev['boot'] and
                     s['scope']!=prev['scope'] and s['begin']>=prev['end'])))
        rows={}
        for n,v in s['rows'].items():
            require(len(v)==4 and all(len(pair)==2 for pair in v))
            rows[n]=[{arm:[copy,total] for arm,copy,total in pair} for pair in v]
            require(all(p['raw'][0]==p['raw'][1] for p in rows[n]))
        sums[g]=paired_sums(rows,g);prev=s
        results[g]=dict(pin=p,host_peak=s['host_peak'],torch_reserved=s['torch_reserved'],**sums[g])
    return dict(qualification=QUAL,platform=prev['platform'],caps=results,advance=all(v['advance'] for v in sums.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    for cmd in ('run','audit'):
        s=sub.add_parser(cmd)
        for k in ('base','anchor','group','mc1'):s.add_argument(k,type=Path)
        if cmd=='run':
            s.add_argument('crc',type=Path);s.add_argument('lib',type=Path);s.add_argument('cap',type=int,choices=(2,4))
        else:
            s.add_argument('study',type=Path);s.add_argument('pins',nargs=2)
    a=p.parse_args();groups=sources(a.anchor,a.group,a.mc1)
    cert=admission(SimpleNamespace(base=a.base,pins=PINS),groups)
    require(cert==read(a.base/'gpu-v1/verified.json',QUAL))
    print(json.dumps(run(a,groups,cert) if a.mode=='run' else audit(a,cert),sort_keys=True,allow_nan=False))
