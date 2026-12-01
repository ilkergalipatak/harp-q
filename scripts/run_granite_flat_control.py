"""Verify the selected projection weights on physical GPU 0 without loading a Granite model."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time
import numpy as np
from audit_marian_bands import GPU,read,require
from budget_scope import cgroup,read_bytes
from harpq.granite_flat_control import checked,geometry
from harpq.granite_progressive import BF16_INDEX,CRC_LIB,name_for
from harpq.integrity import sha256_file
from prepare_granite_flat_control import PINS


def gpu_flat(raw,shape,stored,used):
    import torch
    n=shape[0]*shape[1]
    require(raw.is_cuda and raw.is_contiguous() and raw.dtype==torch.uint8 and
            raw.numel()==geometry(shape,stored) and used in (6,8) and used<=stored,'bad device image')
    scale=raw[:n//16].view(torch.float16).float().reshape(-1,1);codes=raw[n//16:]
    if stored==6:
        group=codes.reshape(-1,3).int()
        word=group[:,0]|(group[:,1]<<8)|(group[:,2]<<16)
        codes=torch.stack([(word>>shift)&63 for shift in (0,6,12,18)],dim=1)
    top=(codes.reshape(-1,32)>>(stored-used))
    sign=1<<(used-1);width=1<<(8-used)
    return (torch.where((top&sign)!=0,-scale,scale)*((top&(sign-1)).float()*width+(width-1)*.5)
            ).reshape(shape).bfloat16()


def direct(path,size,buffer,entry,crc):
    require(size==entry[0] and size%4096==0 and not buffer.ctypes.data%4096,'extent/arena')
    fd=os.open(path,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
    try:
        require(os.fstat(fd).st_size==size and os.preadv(fd,[buffer[:size]],0)==size,'short direct read')
    finally:os.close(fd)
    checked(buffer[:size].tobytes(),entry,crc)
    return buffer[:size]


def run(a):
    import torch
    from harpq import mixtral_wsl as wsl
    from harpq.mistral_packing import native_checksum
    from granite_rtn_stream import MANIFEST,open_reader,device_weight
    flat=a.study;p=flat.parent;old=p/'rtn-wire-v1';cg=cgroup(4)
    require(not (p.parent/'assets/model-00001-of-00002.safetensors').exists()
            and not (p.parent/'assets/model-00002-of-00002.safetensors').exists(),'publisher weights visible')
    prog=a.mode=='progressive'
    require((old/'manifest.json').exists()==prog and (old/'pack').exists()==prog
            and (flat/'images.json').exists()!=prog and (flat/'8').is_dir()!=prog and
            (flat/'6').is_dir()==(a.mode=='dual'),'unsealed namespace')
    require(sha256_file(a.lib)==CRC_LIB,'CRC library');crc=native_checksum(a.lib)
    rows=read(flat/'routes.json',a.routes)
    require([r['source'] for r in rows]==list(PINS) and all((r['request'],r['position'])==(2,16)
            for r in rows),'wrong selector')
    if prog:
        manifest,reader=open_reader(old/'manifest.json',old/'pack',a.lib)
        buf=np.empty(reader.max_payload,'u1');identity=MANIFEST
    else:
        idx=read(flat/'images.json',a.images)
        require(idx['source']==BF16_INDEX and idx['version']=='flat-g32-control-v1' and
                idx['values']==1207959552 and len(idx['images'])==1536,'unknown bank')
        identity=a.images
        base=np.empty(geometry((1024,1024),8)+4095,'u1');buf=base[(-base.ctypes.data)%4096:]
    result=[]
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        require(torch.cuda.memory_allocated()==0,'not fresh')
        torch.cuda.reset_peak_memory_stats();begin=time.monotonic_ns()
        for r in rows:
            calls=[];start=read_bytes()
            require(len(r['routes'])==24,'missing layers')
            for layer,ids in enumerate(r['routes']):
                require(len(ids)==len(set(ids))==8,'not eight unique experts')
                for rank,e in enumerate(ids):
                    used=8 if rank<2 else 6
                    for part,cols in (('input',1024),('output',512)):
                        shape=(1024,cols);name=name_for(layer,e,part)
                        if prog:
                            require(tuple(manifest['matrices'][name]['shape'])==shape,'wrong geometry')
                            d,fr,compact=reader.load(name,used//2,buf)
                            require(d==used//2,'unexpected prefix fallback')
                            gpu=torch.from_numpy(buf[:compact]).cuda()
                            mat=device_weight(gpu[None],*shape,d)[0];reads=d
                        else:
                            bits=8 if a.mode=='single' else used;fr=geometry(shape,bits)
                            data=direct(flat/str(bits)/name,fr,buf,idx['images'][name][str(bits)],crc)
                            gpu=torch.from_numpy(data).cuda()
                            mat=gpu_flat(gpu,shape,bits,used);reads=1
                        require(mat.is_cuda and mat.dtype==torch.bfloat16 and tuple(mat.shape)==shape,'device weight')
                        digest=sha256(mat.contiguous().view(torch.int16).cpu().numpy()).hexdigest()
                        calls.append([name,used,reads,fr,gpu.nbytes,digest]);del gpu,mat
            result.append(dict(calls=calls,guest=read_bytes()-start))
        peak=torch.cuda.max_memory_allocated();end=time.monotonic_ns()
    events=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    require(events['oom']==events['oom_kill']=='0','host OOM')
    return dict(mode=a.mode,routes=a.routes,identity=identity,gpu=GPU,idle=idle,rows=result,scope=cg.name,
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),begin=begin,end=end,
                host_limit=int((cg/'memory.max').read_text()),swap=int((cg/'memory.swap.max').read_text()),
                host_peak=int((cg/'memory.peak').read_text()),allocated_peak=peak,
                torch=torch.__version__,cuda=torch.version.cuda)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('progressive','single','dual'));p.add_argument('study',type=Path)
    p.add_argument('lib',type=Path);p.add_argument('routes');p.add_argument('images')
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
