"""TTFT on the qualified ME1 WMT workers, without copying scores in the timed path."""
import argparse
import json
from pathlib import Path
import sys
import time

from audit_marian_bands import GPU, SEAL, read, require
from audit_marian_wmt_teacher import PANEL
from budget_scope import cgroup, read_bytes
from harpq.integrity import sha256_file
from harpq.marian_band_cache import receipt
from harpq.marian_full_stream import ME1, META, WMT_VIEW, blind_sources
from harpq.marian_encoder_host import host_schedule
from harpq.marian_encoder_device import DeviceBlock,clock_schedule
from harpq.marian_generate import cap, free_decode
from harpq.marian_translation_clock import schedule
from marian_encoder_stage import checksum
from marian_full_stream import blocks, setup

def sentence(src,net,projs,cfg,a,m,crc,stream,tier=None,device=None):
    import torch
    reads=[];stamps=[];kv=None;enc=net.model.encoder
    before=read_bytes()
    begin=time.monotonic_ns()
    for p in projs:p.tags.reset()
    x=torch.tensor([src],device='cuda')
    if stream:
        with blocks(enc,cfg,a.me1,m,crc,reads,tier,device) as arena:
            encoded=enc(input_ids=x)
    else:encoded=enc(input_ids=x)
    split=len(reads)
    def step(token):
        nonlocal kv
        o=net(encoder_outputs=encoded,decoder_input_ids=torch.tensor([[token]],device='cuda'),
              past_key_values=kv,use_cache=True)
        kv=o.past_key_values
        emitted=int(o.logits[0,0].argmax())
        stamps.append(time.monotonic_ns())
        return emitted
    ids,capped=free_decode(step,cfg.decoder_start_token_id,cfg.eos_token_id,cap(len(src)))
    guest=read_bytes()-before
    require(not stream or (not len(enc.layers) and arena() is None),'retained ME1 arena')
    require(encoded.last_hidden_state.is_cuda and len(kv)==6 and all(len(l)==4 and
            all(z.is_cuda for z in l) for l in kv),'incomplete GPU state')
    require(all(len(p.rows)==len(p.events)==len(ids) for p in projs),'partial decoder ledger')
    bands=bytes(p.rows[t][1] for t in range(len(ids)) for p in projs)
    packet=receipt(bands,(p.events[t] for t in range(len(ids)) for p in projs))
    for p in projs:p.events.clear();p.rows.clear()
    extra={}
    if tier is not None:extra['host']=tier.events;tier.events=[]
    if device is not None:extra['device_after_decode']=[device.slot.data_ptr(),device.slot.untyped_storage().nbytes()]
    return dict(**extra,ids=ids,capped=capped,bands=bands.hex(),**packet,blocks=reads[:split],
                target_reads=reads[split:],begin=begin,emissions=stamps,guest=guest)


def run(a):
    import torch
    from transformers import MarianConfig
    from harpq import mixtral_wsl as wsl
    cg=cgroup(4);m=read(a.me1/'manifest.json',ME1);meta=read(a.out/'meta.json',META)
    seal=read(a.six/'core/seal.json',SEAL);config=a.me1/'config.json'
    view=read(a.wmt,WMT_VIEW);inputs=blind_sources(view['rows'])
    require(view['panel']==PANEL and sha256_file(config)==seal['config'],'unregistered model/panel')
    cfg=MarianConfig.from_json_file(config);cfg._attn_implementation='eager'
    crc=checksum(a.lib);tier=None;device=None;extra={};mib=336
    device_clock=getattr(a,'device_clock',False)
    bounded=getattr(a,'host_tier',False) or device_clock
    if bounded:
        from cap_marian_full_stream import enforce,host_tier
        from harpq.marian_capacity import validate_admission
        mode='stream'
        if device_clock:
            mib,kept,order=clock_schedule(a.period,len(inputs));policy='bypass'
            if kept:device=DeviceBlock()
        else:policy,order=host_schedule(a.period,len(inputs))
    else:mode,order=schedule(a.period,len(inputs))
    require(mode==a.mode,'incorrect period')
    with wsl.gpu_lock(GPU),torch.inference_mode():
        idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
        torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        require(torch.cuda.memory_allocated()==0,'not a fresh worker')
        if bounded:proof,initial=enforce(torch,mib<<20)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic_ns()
        net,projs,tied,unpack=setup(a,mode,meta,seal,cfg)
        if bounded:tier,retained=host_tier(torch,policy)
        torch.cuda.synchronize();ready=time.monotonic_ns();rows=[]
        for j,i in enumerate(order):
            r=sentence(inputs[i],net,projs,cfg,a,m,crc,mode=='stream',tier,device)
            rows.append(dict(id=view['rows'][i]['id'],**r))
            if (j+1)%32==0:print('period',a.period,'visits',j+1,'/',len(order),file=sys.stderr,flush=True)
        end=time.monotonic_ns();peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
        if tier is not None:
            proof.update(error=None,at='complete',free_after=torch.cuda.mem_get_info(0)[0],peak=peak,reserved=reserved,
                         run_ooms=torch.cuda.memory_stats()['num_ooms']-initial)
            validate_admission(proof,mib<<20,len(rows),len(order))
            extra=dict(proof=proof,retained=retained,policy=policy,arenas=tier.arenas)
            if device_clock:extra['retained_block']=1 if kept else None
    events=dict(l.split() for l in (cg/'memory.events').read_text().splitlines())
    require(events['oom']==events['oom_kill']=='0','OOM')
    return dict(**extra,mode=mode,period=a.period,view=WMT_VIEW,meta=META,me1=ME1,vocab=tied,
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),scope=cg.name,
                gpu=GPU,idle=idle,start=start,ready=ready,end=end,rows=rows,unpack_calls=unpack.calls,
                torch=torch.__version__,cuda=torch.version.cuda,host_peak=int((cg/'memory.peak').read_text()),
                cap=int((cg/'memory.max').read_text()),swap=int((cg/'memory.swap.max').read_text()),peak=peak,reserved=reserved)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('resident','stream'))
    for k in ('six','me1','out','lib','unpack','wmt'):p.add_argument(k,type=Path)
    p.add_argument('period',type=int);p.add_argument('--host-tier',action='store_true')
    p.add_argument('--device-clock',action='store_true')
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
