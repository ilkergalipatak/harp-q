"""ME1 whole-model gate: prepare the small core, or translate in a single isolated worker."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import weakref

from audit_marian_bands import GPU, SEAL, read, require
from audit_marian_wmt_teacher import CAL, PANEL
from budget_scope import cgroup, read_bytes
from harpq.integrity import sha256_file
from harpq.marian_band_cache import receipt
from harpq.marian_encoder_stream import check_record, layout, shapes
from harpq.marian_full_stream import ME1, UNPACK, TIES, WMT_VIEW, blind_sources, inspect_case
from harpq.marian_generate import cap, free_decode
from marian_encoder_stage import checksum


def vocab(values):
    import torch
    first=values[0]
    require(all(v.shape==(58101,512) and v.dtype==torch.float32 and v.is_contiguous()
                and v.data_ptr()==first.data_ptr() for v in values),'lost trained vocabulary ties')
    return sha256(first.detach().cpu().numpy()).hexdigest()


def prepare(six, out):
    import torch
    from run_marian_bands import checked
    seal=read(six/'core/seal.json',SEAL)
    state=torch.load(checked(six/'core/shared.pt',seal['shared']),weights_only=True,map_location='cpu')
    digest=vocab([state[k] for k in TIES])
    removed={f'model.encoder.layers.{i}.{k}' for i in range(6) for k in shapes()}
    require({k for k in state if k.startswith('model.encoder.layers.')}==removed,'wrong encoder inventory')
    keep={k:t for k,t in state.items() if k not in removed}
    backing=lambda t:t.untyped_storage().data_ptr()
    require(not {backing(state[k]) for k in removed}.intersection(map(backing,keep.values())),'unstripped storage')
    out.mkdir(mode=0o700);p=out/'thin.pt';torch.save(keep,p)
    return dict(core=SEAL,me1=ME1,thin=sha256_file(p),vocab=digest,cal=CAL,unpack=UNPACK)


def direct_record(fixture,i,dst):
    buf=dst.numpy();fd=os.open(fixture/f'layer-{i}.me1',os.O_RDONLY|os.O_DIRECT)
    try:
        require(os.fstat(fd).st_size==buf.nbytes,'wrong encoder frame size')
        count=os.preadv(fd,[buf],0);require(count==buf.nbytes,'incomplete direct read')
        return count
    finally:os.close(fd)


@contextmanager
def blocks(encoder,cfg,fixture,manifest,crc,reads,tier=None,device=None):
    """One source; sequential GPU stream protects device reuse; DMA fence protects pinned reuse."""
    import torch
    from transformers.models.marian.modeling_marian import MarianEncoderLayer
    rows,n,b=layout(shapes())
    require(not len(encoder.layers) and manifest['rows']==rows,'wrong stream entry')
    with torch.device('meta'):template=MarianEncoderLayer(cfg).eval()
    host=torch.empty(b+4095,dtype=torch.uint8,pin_memory=True);off=(-host.data_ptr())%4096
    host=host[off:off+b];gpu=torch.empty(n,dtype=torch.uint8,device='cuda')
    if tier is not None:
        require(host.is_pinned() and not host.data_ptr()%4096,'bad pinned staging')
        tier.arenas.append([host.untyped_storage().nbytes(),gpu.untyped_storage().nbytes()])
    views={k:gpu[o:o+size].view(torch.float32).reshape(d) for k,d,o,size in rows};dma=torch.cuda.Event()
    def fetch(i,dst):return direct_record(fixture,i,dst)
    def verify(i,dst):check_record(dst.numpy(),n,manifest['records'][i],crc)
    def upload(dst,data):
        dst.copy_(data[:n],non_blocking=True);dma.record()
        return dst.numel()
    class Layer(torch.nn.Module):
        def __init__(self,i):super().__init__();self.i=i
        def forward(self,*args,**kwargs):
            if self.i:dma.synchronize()
            if device is not None:
                dst,count,tag,copied=device.resolve(self.i,gpu,lambda:tier.acquire(self.i,host,fetch,verify),
                                                   lambda:torch.empty_like(gpu),upload)
                tier.events.append([self.i,count,tag]);reads.append([self.i,count,copied])
                if self.i==1:
                    require(dst is device.slot and dst.is_cuda and dst.data_ptr()!=gpu.data_ptr(),'aliased retained block')
                    selected={k:dst[o:o+size].view(torch.float32).reshape(d) for k,d,o,size in rows}
                else:selected=views
                return torch.func.functional_call(template,selected,args,kwargs,strict=True)
            if tier is None:
                data=host;count=fetch(self.i,data);verify(self.i,data)
            else:
                data,count,slot=tier.acquire(self.i,host,fetch,verify)
                tier.events.append([self.i,count,slot])
            gpu.copy_(data[:n],non_blocking=True);dma.record()
            reads.append([self.i,count,n])
            return torch.func.functional_call(template,views,args,kwargs,strict=True)
    encoder.layers=torch.nn.ModuleList(Layer(i) for i in range(6))
    try:yield weakref.ref(gpu)
    finally:
        torch.cuda.synchronize()
        encoder.layers=torch.nn.ModuleList()
        views.clear()
        del gpu,host


def setup(a,mode,meta,seal,cfg,*,folded=False):
    import copy
    import torch
    from transformers import MarianMTModel
    from run_marian_bands import checked
    from marian_cached_projection import CachedProjection
    from harpq.mistral_packing import native_checksum
    from harpq.marian_unpack import Unpack
    from run_marian_wmt_generate import LIB
    six=a.six;original=six/'core/shared.pt';thin=a.out/'thin.pt';stream=mode=='stream'
    require(not (six.parent/'assets/pytorch_model.bin').exists() and not (six/'oracle').exists()
            and not (six/'core/panel.json').exists(),'reference or targets exposed')
    require((not original.exists() if stream else not thin.exists()) and
            all((a.me1/f'layer-{i}.me1').exists()==stream for i in range(6)),'incorrect weight mounts')
    cfg0=copy.deepcopy(cfg)
    if stream:cfg0.encoder_layers=0
    net=MarianMTModel(cfg0).eval()
    state=torch.load(checked(thin,meta['thin']) if stream else checked(original,seal['shared']),
                     map_location='cpu',weights_only=True)
    require(vocab([state[k] for k in TIES])==meta['vocab'],'incorrect shared vocabulary')
    missing,extra=net.load_state_dict(state,strict=False)
    require(not extra and set(missing)=={f'model.decoder.layers.{i}.fc2.weight' for i in range(6)},'incorrect decoder')
    del state
    enc=net.model.encoder;net.config=net.model.config=enc.config=net.model.decoder.config=cfg
    require(len(enc.layers)==(0 if stream else 6),'incorrect encoder')
    # Upload the actual shared parameter exactly once, before recursively moving the other modules.
    owners=[net.get_submodule(k.rsplit('.',1)[0]) for k in TIES]
    require(vocab([m.weight for m in owners])==meta['vocab'],'incorrect model embedding')
    shared=torch.nn.Parameter(owners[0].weight.detach().cuda(),requires_grad=False)
    for m in owners:m.weight=shared
    fixed=read(six/'cal-run/result.json',CAL)['fixed'];projs=[]
    native=native_checksum(checked(a.lib,LIB));unpack=Unpack(checked(a.unpack,UNPACK))
    for i,l in enumerate(net.model.decoder.layers):
        if folded:
            from marian_static_projection import FoldedProjection
            p=FoldedProjection(six/'pack',i,l.fc2.bias,seal,fixed[i],native)
        else:
            p=CachedProjection(SimpleNamespace(weights=six/'pack',arm='dynamic'),i,l.fc2.bias,seal,fixed[i],'wide')
            p.reader.checksum=native;p.expand_selected=unpack
        l.fc2=p;projs.append(p)
    net.cuda();actual=vocab([m.weight for m in owners])
    require(actual==meta['vocab'] and all(m.weight.is_cuda for m in owners),'wrong GPU vocabulary')
    return net,projs,actual,unpack


def translate(net,projs,src,cfg,stream,a,m,crc,mark,tier=None,device=None):
    import torch
    enc=net.model.encoder;reads=[]
    for p in projs:p.tags.reset()
    x=torch.tensor([src],device='cuda')
    start=read_bytes()
    if stream:
        with blocks(enc,cfg,a.me1,m,crc,reads,tier,device) as arena:
            encoded=enc(input_ids=x)
        require(not len(enc.layers) and arena() is None,'encoder workspace survived source pass')
    else:encoded=enc(input_ids=x)
    hidden=encoded.last_hidden_state
    require(hidden.device==x.device and hidden.dtype==torch.float32 and hidden.shape==(1,len(src),512)
            and torch.isfinite(hidden).all(),'invalid source output')
    digest=sha256(hidden.detach().cpu().contiguous().numpy()).hexdigest()
    split=len(reads);middle=read_bytes();mark('source')
    scores=[];kv=None
    def step(token):
        nonlocal kv
        out=net(encoder_outputs=encoded,decoder_input_ids=torch.tensor([[token]],device='cuda'),
                past_key_values=kv,use_cache=True)
        kv=out.past_key_values;score=out.logits[0,0];t=len(scores)+1
        require(len(kv)==6 and all(len(layer)==4 and all(z.device==hidden.device and z.dtype==hidden.dtype and
                tuple(z.shape)==(1,8,t if j<2 else len(src),64) for j,z in enumerate(layer)) for layer in kv),
                'KV left GPU or wrong self/cross history')
        require(score.shape==(58101,) and score.dtype==torch.float32 and torch.isfinite(score).all(),'invalid logits')
        scores.append(sha256(score.detach().cpu().contiguous().numpy()).hexdigest())
        return int(score.argmax())
    ids,capped=free_decode(step,cfg.decoder_start_token_id,cfg.eos_token_id,cap(len(src)))
    require(all(len(p.rows)==len(p.events)==len(ids) for p in projs),'incomplete decoder traces')
    bands=bytes(p.rows[t][1] for t in range(len(ids)) for p in projs)
    packet=receipt(bands,(p.events[t] for t in range(len(ids)) for p in projs))
    for p in projs:p.events.clear();p.rows.clear()
    row=dict(src=src,ids=ids,capped=capped,hidden=digest,scores=scores,kv_steps=len(scores),bands=bands.hex(),**packet)
    flow=dict(encode=reads[:split],decode=reads[split:],arena_after=0,guest_encode=middle-start,guest_decode=read_bytes()-middle)
    mark('decode')
    events=[] if tier is None else tier.events
    inspect_case(row,flow,src,stream,ram_hits=tuple(i for i,count,tag in events if not count and tag>=0),
                 gpu_hits=tuple(i for i,_,tag in events if tag==-2))
    if device is not None:
        slot=device.slot
        require(slot.is_cuda and slot.is_contiguous() and slot.storage_offset()==0,'invalid live encoder block')
        flow['device_after_decode']=[slot.data_ptr(),slot.untyped_storage().nbytes()]
    return row,flow


def run(a):
    import torch
    from harpq import mixtral_wsl as wsl
    from transformers import MarianConfig
    cg=cgroup(4);meta=read(a.out/'meta.json',a.pin);m=read(a.me1/'manifest.json',ME1)
    seal=read(a.six/'core/seal.json',SEAL);config=a.me1/'config.json'
    require(sha256_file(config)==seal['config'] and (meta['core'],meta['cal'],meta['me1'],meta['unpack'])==
            (SEAL,CAL,ME1,UNPACK),'wrong fixtures')
    cfg=MarianConfig.from_json_file(config);cfg._attn_implementation='eager'
    crc=checksum(a.lib)
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);begin=time.monotonic_ns()
        torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        phases=[];rows=[];flows=[]
        def mark(name):
            torch.cuda.synchronize()
            phases.append([name,torch.cuda.memory_allocated(),torch.cuda.max_memory_allocated(),
                           torch.cuda.memory_reserved(),torch.cuda.max_memory_reserved()])
            torch.cuda.reset_peak_memory_stats()
        require(torch.cuda.memory_allocated()==0,'not a fresh process')
        torch.cuda.reset_peak_memory_stats()
        net,projs,tied,unpack=setup(a,a.mode,meta,seal,cfg);mark('setup')
        inputs=m['source_ids']
        if a.wmt:
            view=read(a.wmt,WMT_VIEW);require(view['panel']==PANEL,'wrong WMT panel')
            inputs=blind_sources(view['rows'])
        for ordinal,src in enumerate(inputs,1):
            row,flow=translate(net,projs,src,cfg,a.mode=='stream',a,m,crc,mark)
            rows.append(row);flows.append(flow)
            if ordinal%16==0:print(a.mode,ordinal,'/',len(inputs),file=sys.stderr,flush=True)
        mark('exit');end=time.monotonic_ns()
    events=dict(l.split() for l in (cg/'memory.events').read_text().splitlines())
    require(events['oom']==events['oom_kill']=='0','OOM')
    return dict(mode=a.mode,pin=a.pin,vocab=tied,tied_refs=len(TIES),idle=idle,gpu=GPU,begin=begin,end=end,
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),scope=cg.name,cap=4,swap=0,
                host_peak=int((cg/'memory.peak').read_text()),torch=torch.__version__,cuda=torch.version.cuda,
                rows=rows,flows=flows,phases=phases,unpack_calls=unpack.calls,**({'view':WMT_VIEW} if a.wmt else {}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','resident','stream'))
    for k in ('six','me1','out','lib','unpack'):p.add_argument(k,type=Path)
    p.add_argument('--pin');p.add_argument('--wmt',type=Path);a=p.parse_args()
    print(json.dumps(prepare(a.six,a.out) if a.mode=='prepare' else run(a),sort_keys=True,allow_nan=False))
