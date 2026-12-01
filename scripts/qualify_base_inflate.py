"""On-device correctness only; the expected compact tensor is never uploaded for comparison."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import time
import zlib
import numpy as np

from audit_micro_teacher import read,require
from audit_micro_wire import GPU,verify_admission
from harpq.anchor_residency import sizes
from harpq.down_transport import BLOCK,HEADER,stage_upload
from harpq.integrity import sha256_file
from screen_base_transport import physical_cells,sources

SCREEN='7e76fb2b5bc2ebe53471b333cd6b1a757cc75c7703884eb1f68dbf18724f204e'
BASES='53c7905d5e206504948b6a2c72b3064931268ac580a5ccb83778b703a3fb3200'
LIB='b4841dbf23d29af256fe54a56438891468ea5279a21b80de6b0a6a82b0de8564'


def cases(base,groups,g):
    q=read(base/'verified.json',SCREEN);require(q['advance'])
    rows=read(base/'stages.json',BASES)['rows']
    mats={n:m for _,idx,_ in groups for n,m in idx.items()}
    pairs=[gpu for cap,gpu,_,_ in physical_cells(base.parent/'replicate-midpoint-v1',mats) if cap==g]
    require(len(pairs)==2 and pairs[0]==pairs[1])
    chosen={}
    for n in sorted(set(rows)-pairs[0],key=lambda n:(int(n.split('.')[2]),n)):
        chosen.setdefault(n.split('.')[-1],n)
    require(len(chosen)==7)
    sideband=sum(4*(v['blocks']+1) for n,v in rows.items() if n not in pairs[0])
    return sorted(chosen.values()),rows,sideband


class Device:
    def __init__(self,path):
        require(sha256_file(path)==LIB)
        self.lib=ct.CDLL(str(path.resolve()));self.op=self.lib.harpq_base_inflate
        p=ct.c_void_p;u=ct.c_uint
        self.op.argtypes=[p,u,p,p,u,p,p];self.op.restype=ct.c_int

    def unpack(self,blob,offsets,size):
        import torch
        def upload(array):
            host=torch.empty(array.shape,dtype=torch.from_numpy(array).dtype,pin_memory=True)
            host.numpy()[:]=array
            return host,host.to('cuda',non_blocking=True)
        h,b=upload(np.frombuffer(blob,'u1').copy())
        ho,o=upload(np.asarray(offsets,dtype='<i4'))
        out=torch.empty(size,dtype=torch.uint8,device='cuda')
        status=torch.full((len(offsets)-1,),-1,dtype=torch.int32,device='cuda')
        require(len(offsets)-1==(size+BLOCK-1)//BLOCK and
                self.op(b.data_ptr(),b.numel(),o.data_ptr(),out.data_ptr(),size,status.data_ptr(),
                        torch.cuda.current_stream().cuda_stream)==0)
        flags=status.cpu().tolist()
        return flags,(out.cpu().numpy() if all(v==1 for v in flags) else None)


def controls(op):
    import random
    data=(b'harp-q'*11000)[:BLOCK];labels=[]
    for level,strategy,kind in [(0,zlib.Z_DEFAULT_STRATEGY,0),(1,zlib.Z_FIXED,1),(1,zlib.Z_DEFAULT_STRATEGY,2)]:
        obj=zlib.compressobj(level,zlib.DEFLATED,15,8,strategy);payload=obj.compress(data)+obj.flush()
        require((payload[2]>>1)&3==kind)
        wire=HEADER.pack(len(payload))+payload
        flags,out=op.unpack(wire,[0,len(wire)],len(data))
        require(flags==[1] and out.tobytes()==data);labels.append(['stored','fixed','dynamic'][kind])
    bad=wire[:-1]+bytes([wire[-1]^1])
    require(op.unpack(bad,[0,len(bad)],len(data))==([0],None))
    require(op.unpack(wire,[1,len(wire)],len(data))==([0],None))
    mixed=random.Random(8134).randbytes(BLOCK)+b'end'
    blob,offs=stage_upload(mixed);flags,out=op.unpack(blob,offs,len(mixed))
    require(flags==[1,1] and out.tobytes()==mixed)
    return labels+['bad-adler-rejected','bad-offset-rejected','raw-and-short']


def run(a,groups):
    import torch
    from budget_scope import cgroup
    from harpq import mixtral_wsl as wsl
    from harpq.anchor_native import CompactReader
    from harpq.mistral_cell_reader import CellReader
    from harpq.mistral_packing import native_checksum
    from screen_k_attest import CRC
    cg=cgroup(a.gib);selected,rows,_=cases(a.base,groups,a.gib)
    require(sha256_file(a.crc)==CRC);crc=native_checksum(a.crc);records={}
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);begin=time.monotonic_ns()
        op=Device(a.lib);checks=controls(op)
        for root,idx,mc1 in groups:
            for n in selected:
                if n not in idx:continue
                m=idx[n];size=sizes(m,1)[1];plain=np.empty(size,'u1')
                rd=(CellReader if mc1 else CompactReader)(root,{n:m},checksum=crc)
                try:require(rd.load(n,1,plain)==(1,m['size'][0],size))
                finally:rd.close()
                blob,offs=stage_upload(plain);v=rows[n]
                require(len(blob)==v['wire'] and len(offs)==v['blocks']+1 and sha256(plain).hexdigest()==v['sha'])
                flags,out=op.unpack(blob,offs,size)
                require(all(f==1 for f in flags) and np.array_equal(out,plain))
                records[n]=dict(device_sha=sha256(out).hexdigest(),size=size,blocks=len(flags),
                                record_h2d=len(blob),offset_h2d=4*len(offs))
        end=time.monotonic_ns();peak=torch.cuda.max_memory_reserved()
    events=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    require(events['oom']==events['oom_kill']=='0' and set(records)==set(selected))
    return dict(gpu=GPU,idle=idle,lib=LIB,screen=SCREEN,cap=a.gib,checks=checks,records=records,
                begin=begin,end=end,scope=cg.name,swap=0,host_peak=int((cg/'memory.peak').read_text()),
                torch_reserved=peak,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def audit(a,groups):
    old=None;before=None;caps={};bills={}
    for g,pin in enumerate(a.pins,1):
        cap=2*g;r=read(a.base/'gpu-v1'/f'cap-{cap}.json',pin)
        verify_admission(GPU,r['idle'])
        require((r['gpu'],r['lib'],r['screen'],r['cap'],r['swap'])==(GPU,LIB,SCREEN,cap,0)
                and 0<r['host_peak']<=cap<<30 and r['torch_reserved']>0 and r['scope'].startswith('run-')
                and r['begin']<r['end'] and (before is None or
                (r['boot']==before['boot'] and r['scope']!=before['scope'] and r['begin']>=before['end'])))
        sel,rows,extra=cases(a.base,groups,cap)
        require(set(r['records'])==set(sel) and r['checks']==
                ['stored','fixed','dynamic','bad-adler-rejected','bad-offset-rejected','raw-and-short'])
        for n in sel:
            v=rows[n];require(r['records'][n]==dict(device_sha=v['sha'],size=v['plain'],blocks=v['blocks'],
                                                    record_h2d=v['wire'],offset_h2d=4*(v['blocks']+1)))
        require(old is None or old==r['records']);old=r['records'];before=r
        s=read(a.base/'verified.json',SCREEN)['caps'][str(cap)]
        bills[str(cap)]=dict(sideband=extra,saved=s['saved']-extra,modeled=s['modeled']+extra,
                             advance=20*(s['saved']-extra)>=s['actual'])
        caps[str(cap)]=dict(host_peak=r['host_peak'],torch_reserved=r['torch_reserved'],scope=r['scope'])
    return dict(screen=SCREEN,library=LIB,caps=caps,records=old,full_step_estimate=bills,
                byte_exact=True,model_inference=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='mode',required=True)
    for cmd in ('run','audit'):
        s=subs.add_parser(cmd)
        for k in ('base','anchor','group','mc1'):s.add_argument(k,type=Path)
        if cmd=='run':
            s.add_argument('crc',type=Path);s.add_argument('lib',type=Path);s.add_argument('gib',type=int,choices=(2,4))
        else:s.add_argument('pins',nargs=2)
    a=p.parse_args();groups=sources(a.anchor,a.group,a.mc1)
    print(json.dumps((run if a.mode=='run' else audit)(a,groups),sort_keys=True,allow_nan=False))
