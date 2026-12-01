"""Matched original/compact selected projection qualification; not a throughput benchmark."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
from audit_granite_flat_control import HQ,ROUTES
from audit_marian_bands import read,require,GPU
from budget_scope import cgroup,read_bytes
from harpq.granite_compact_pair import MAGIC,arena,lengths,read_pair
from harpq.granite_progressive import CRC_LIB,name_for
from harpq.integrity import sha256_file


def plan(routes):
    result=[]
    for r in routes:
        result.append([(l,e,4 if rank<2 else 3) for l,ids in enumerate(r['routes']) for rank,e in enumerate(ids)])
    result.append([(l,e,d) for l,e in [(0,0),(23,31)] for d in range(1,5)])
    return result


def run(q,lib,pin,mode):
    import torch
    from harpq import mixtral_wsl as wsl
    from harpq.mistral_packing import native_checksum
    from granite_rtn_stream import open_reader,device_weight
    f=q.parent;old=f.parent/'rtn-wire-v1';is_new=mode=='compact';cg=cgroup(4)
    require((q/'index.json').exists()==is_new and (q/'pack').is_dir()==is_new and
            (old/'manifest.json').exists()!=is_new and (old/'pack').is_dir()!=is_new
            and not (f/'8').exists() and not (f.parent.parent/'assets').exists(),'incorrect namespace')
    require(sha256_file(lib)==CRC_LIB,'CRC library');crc=native_checksum(lib)
    if is_new:
        idx=read(q/'index.json',pin)
        require((idx['codec'],idx['source'],idx['total'],len(idx['records']))==
                (MAGIC,HQ,1283457024,768),'compact release')
        buf=arena()
    else:
        _,reader=open_reader(old/'manifest.json',old/'pack',lib);buf=np.empty(reader.max_payload,'u1')
    groups=plan(read(f/'routes.json',ROUTES));out=[]
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        require(torch.cuda.memory_allocated()==0,'not fresh');begin=time.monotonic_ns()
        for requests in groups:
            rows=[];start=read_bytes()
            for l,e,d in requests:
                key=f'l{l:02}_e{e:02}';digests=[];n=fbytes=hbytes=0
                if is_new:
                    got,fbytes,raw=read_pair(q/'pack'/key,l,e,idx['records'][key],d,buf,crc)
                    require(got==d,'unexpected fallback in complete release')
                    gpu=torch.from_numpy(raw).cuda();hbytes=gpu.nbytes;n=1
                    lengths_by_stage=[v for s in range(d) for v in lengths(s)]
                    pieces=gpu.split(lengths_by_stage)
                for side,(part,cols) in enumerate((('input',1024),('output',512))):
                    if is_new:
                        # Device-to-device rearrangement, not a host upload or a fused performance claim.
                        compact=torch.cat(pieces[side::2]) if d>1 else pieces[side]
                    else:
                        got,size,h=reader.load(name_for(l,e,part),d,buf)
                        require(got==d,'missing original stage')
                        compact=torch.from_numpy(buf[:h]).cuda();fbytes+=size;hbytes+=compact.nbytes;n+=got
                    mat=device_weight(compact[None],1024,cols,d)[0]
                    digests.append(sha256(mat.view(torch.int16).contiguous().cpu().numpy()).hexdigest())
                    del mat,compact
                rows.append([l,e,d,n,fbytes,hbytes,*digests])
                if is_new:del pieces,gpu
            out.append(dict(calls=rows,guest=read_bytes()-start))
        end=time.monotonic_ns()
    events=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    require(events['oom']==events['oom_kill']=='0','host OOM')
    return dict(mode=mode,source=pin if is_new else HQ,routes=ROUTES,gpu=GPU,idle=idle,scope=cg.name,
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),begin=begin,end=end,
                host=int((cg/'memory.max').read_text()),peak=int((cg/'memory.peak').read_text()),
                swap=int((cg/'memory.swap.max').read_text()),torch=torch.__version__,cuda=torch.version.cuda,groups=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('lib',type=Path)
    p.add_argument('pin');p.add_argument('mode',choices=('original','compact'));a=p.parse_args()
    print(json.dumps(run(a.study,a.lib,a.pin,a.mode),sort_keys=True,allow_nan=False))
