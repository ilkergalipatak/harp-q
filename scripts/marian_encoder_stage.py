"""Prepare lossless encoder-only fixtures or run the real resident/streamed encoder (GPU 0)."""
import argparse
import copy
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import numpy as np

from audit_marian_bands import SEAL,read,require,GPU
from harpq.integrity import sha256_file
from harpq.marian_encoder_stream import shapes,layout,inspect_record,check_record
from screen_k_attest import CRC


def checksum(path):
    require(sys.byteorder=='little' and sha256_file(path)==CRC,'wrong host or CRC library')
    fn=ct.CDLL(str(path)).hq_crc32c;fn.argtypes=[ct.c_void_p,ct.c_size_t];fn.restype=ct.c_uint32
    def crc(buf):
        a=np.frombuffer(buf,'u1');return fn(a.ctypes.data,a.size)
    require(crc(b'123456789')==0xe3069283,'CRC32C check');return crc


def state(core,seal):
    import torch
    p=core/'shared.pt';require(sha256_file(p)==seal['shared'],'wrong shared core')
    s=torch.load(p,weights_only=True,map_location='cpu')
    return {k.removeprefix('model.encoder.'):t for k,t in s.items() if k.startswith('model.encoder.')}


def prepare(a):
    import torch
    crc=checksum(a.lib);seal=read(a.core/'seal.json',SEAL);s=state(a.core,seal);spec=shapes();rows,n,b=layout(spec)
    cfg=(a.core/'config.json').read_bytes();require(sha256(cfg).hexdigest()==seal['config'],'wrong config')
    ids=[v['src'] for v in read(a.core/'panel.json',seal['panel'])['test']]
    require(len(ids)==12 and len(set(map(tuple,ids)))==12,'wrong source set')
    a.fixture.mkdir(mode=0o700)
    (a.fixture/'config.json').write_bytes(cfg);records=[]
    for i in range(6):
        body=bytearray(b)
        for k,d,off,size in rows:
            v=s.pop(f'layers.{i}.{k}');require(list(v.shape)==d and v.dtype==torch.float32,'wrong encoder geometry')
            body[off:off+size]=v.contiguous().numpy().tobytes()
        records.append(inspect_record(body,n,crc))
        (a.fixture/f'layer-{i}.me1').write_bytes(body)
    require(set(s)=={'embed_tokens.weight','embed_positions.weight'},'unaccounted encoder state')
    torch.save(s,a.fixture/'common.pt')
    return dict(format='ME1',core=SEAL,config=seal['config'],source_ids=ids,rows=rows,records=records,
                common=sha256_file(a.fixture/'common.pt'),common_bytes=sum(t.numel()*t.element_size() for t in s.values()))


def run(a):
    import torch
    from transformers import MarianConfig
    from transformers.models.marian.modeling_marian import MarianEncoder,MarianEncoderLayer
    from harpq import mixtral_wsl as wsl
    from budget_scope import cgroup,read_bytes
    import time
    cg=cgroup(4);crc=checksum(a.lib);m=read(a.fixture/'manifest.json',a.pin)
    rows,n,b=layout(shapes());require(m['format']=='ME1' and m['core']==SEAL and rows==m['rows']
                                      and len(m['records'])==6,'unadmitted fixture')
    require(sha256_file(a.fixture/'config.json')==m['config'],'wrong config')
    cfg=MarianConfig.from_json_file(a.fixture/'config.json');cfg._attn_implementation='eager'
    stream=a.mode=='stream';bills=[];cases=[];slots=[];receipts=[]
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);t0=time.monotonic_ns()
        torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.reset_peak_memory_stats()
        if not stream:
            require(not (a.fixture/'layer-0.me1').exists(),'streamed encoder visible to control')
            model=MarianEncoder(cfg);model.load_state_dict(state(a.core,read(a.core/'seal.json',SEAL)),strict=True)
            model.eval().cuda();slots=[sum(p.numel()*p.element_size() for p in l.parameters()) for l in model.layers]
        else:
            require(not (a.core/'shared.pt').exists() and not a.original.exists(),'original weights visible')
            thin=copy.deepcopy(cfg);thin.encoder_layers=0;model=MarianEncoder(thin);model.config=cfg
            p=a.fixture/'common.pt';require(sha256_file(p)==m['common'],'wrong shared embeddings')
            model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True);model.eval().cuda()
            with torch.device('meta'):template=MarianEncoderLayer(cfg).eval()
            require({k:tuple(p.shape) for k,p in template.named_parameters()}==shapes(),'wrong template')
            host=torch.empty(b+4095,dtype=torch.uint8,pin_memory=True);off=(-host.data_ptr())%4096
            host=host[off:off+b];gpu=torch.empty(n,dtype=torch.uint8,device='cuda');slots=[gpu.numel()]
            views={k:gpu[start:start+size].view(torch.float32).reshape(d) for k,d,start,size in rows}
            dma=torch.cuda.Event();block_done=torch.cuda.Event()
            class Block(torch.nn.Module):
                def __init__(self,i):super().__init__();self.i=i
                def forward(self,*args,**kwargs):
                    if receipts:dma.synchronize()  # No CPU overwrite while a pinned DMA is outstanding.
                    buf=host.numpy();fd=os.open(a.fixture/f'layer-{self.i}.me1',os.O_RDONLY|os.O_DIRECT)
                    try:
                        require(os.fstat(fd).st_size==b and os.preadv(fd,[buf],0)==b,'short aligned encoder read')
                    finally:os.close(fd)
                    check_record(buf,n,m['records'][self.i],crc)
                    gpu.copy_(host[:n],non_blocking=True);dma.record()
                    out=torch.func.functional_call(template,views,args,kwargs,strict=True)
                    block_done.record();receipts.append([self.i,b,n]);return out
            model.layers=torch.nn.ModuleList(Block(i) for i in range(6));model.eval()
        def digest(x):
            require(x.device.type=='cuda' and x.dtype==torch.float32,'wrong hidden state')
            z=x.detach().cpu().contiguous().numpy();require(np.isfinite(z).all(),'nonfinite hidden state')
            return sha256(z).hexdigest()
        def capture(i):
            def hook(module,args,out):current.append([i,digest(out[0])])
            return hook
        for i,l in enumerate(model.layers):l.register_forward_hook(capture(i))
        for ids in m['source_ids']:
            x=torch.tensor(ids,dtype=torch.int64,device='cuda')[None,:];current=[];before=read_bytes();start=len(receipts)
            out=model(input_ids=x,attention_mask=torch.ones_like(x),return_dict=True).last_hidden_state
            end=digest(out);guest=read_bytes()-before
            batch=receipts[start:];require(batch==([[i,b,n] for i in range(6)] if stream else []),'wrong block lifetime')
            require(list(out.shape)==[1,len(ids),512] and [i for i,_ in current]==list(range(6)) and
                    current[-1][1]==end and guest>=sum(x[1] for x in batch),'incomplete sentence')
            cases.append(dict(ids=ids,layers=current,output=end));bills.append(dict(guest=guest,blocks=batch))
        if stream:block_done.synchronize()
        alloc=torch.cuda.max_memory_allocated();reserve=torch.cuda.max_memory_reserved();t1=time.monotonic_ns()
    ev=dict(l.split() for l in (cg/'memory.events').read_text().splitlines());require(ev['oom']==ev['oom_kill']=='0','OOM')
    return dict(mode=a.mode,manifest=a.pin,idle=idle,gpu=GPU,scope=cg.name,begin=t0,end=t1,cases=cases,bills=bills,
                slots=slots,alloc=alloc,reserve=reserve,cap=4,swap=0,host_peak=int((cg/'memory.peak').read_text()),
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),torch=torch.__version__,cuda=torch.version.cuda)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','resident','stream'))
    for k in ('core','fixture','lib'):p.add_argument(k,type=Path)
    p.add_argument('--pin');p.add_argument('--original',type=Path);a=p.parse_args()
    print(json.dumps(prepare(a) if a.mode=='prepare' else run(a),sort_keys=True,allow_nan=False))
