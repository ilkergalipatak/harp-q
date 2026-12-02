"""Fresh, offline streamed Marian request worker; outputs hashes, never weights or KV."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from audit_marian_bands import GPU,SEAL,read,require
from budget_scope import cgroup,read_bytes
from harpq.marian_full_stream import META,ME1
from harpq.marian_generate import cap
from harpq.marian_live_gap import schedule
from harpq.mixtral_wsl import gpu_lock,check_idle,verify_cuda_mask
from marian_full_stream import blocks,setup,checksum


def tensor_digest(*tensors):
    h=sha256()
    for tensor in tensors:h.update(tensor.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def instrument(proj,gap):
    get=proj.get_codes;direct=proj.reader.direct_read;upload=proj._upload
    meter=dict(step=-1,asked=[],reads=[],uploads=[])
    def get_codes(band,device):
        deferred=gap==proj.i and meter["step"] in (2,3)
        meter["asked"].append((band,deferred))
        return (None,[]) if deferred else get(band,device)
    def direct_read(fd,buf,offset):
        size=direct(fd,buf,offset);meter["reads"].append([offset,size]);return size
    def copy(h,g):
        size=upload(h,g);meter["uploads"].append(size);return size
    require(proj.reader.direct,"not direct")
    proj.get_codes=get_codes;proj.reader.direct_read=direct_read;proj._upload=copy
    return meter


def run(a):
    import torch
    from transformers import MarianConfig
    cg=cgroup(4);meta=read(a.out/"meta.json",META);m=read(a.me1/"manifest.json",ME1)
    seal=read(a.six/"core/seal.json",SEAL);cfg_file=a.me1/"config.json"
    require(sha256(cfg_file.read_bytes()).hexdigest()==seal["config"] and
            not (a.six/"core/panel.json").exists(),"source-only config")
    cfg=MarianConfig.from_json_file(cfg_file);cfg._attn_implementation="eager"
    fixed=None
    if a.history:
        fixed=read(a.history,a.pin)
        require(a.arm=="matched" and len(fixed)==len(m["source_ids"])==12,"wrong matched histories")
    else:require(a.arm!="matched" and not a.pin,"missing matched history")
    target={"early":0,"late":5,"repair":0}.get(a.arm,-1)
    crc=checksum(a.lib);rows=[]
    with gpu_lock(GPU),torch.inference_mode():
        idle=check_idle(GPU);verify_cuda_mask(GPU)
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        net,projs,_,_=setup(a,"stream",meta,seal,cfg)
        meters=[instrument(p,target) for p in projs]
        for q,src in enumerate(m["source_ids"]):
            for p in projs:p.tags.reset();p.rows.clear();p.events.clear()
            reads=[];start=read_bytes()
            with blocks(net.model.encoder,cfg,a.me1,m,crc,reads) as arena:
                encoded=net.model.encoder(input_ids=torch.tensor([src],device="cuda"))
            require(arena() is None and not len(net.model.encoder.layers),"retained encoder workspace")
            middle=read_bytes();hidden=encoded.last_hidden_state
            require(hidden.is_cuda and torch.isfinite(hidden).all(),"invalid encoder result")
            row=dict(src=src,hidden=tensor_digest(hidden),encode=reads,steps=[],guest_encode=middle-start)
            token=cfg.decoder_start_token_id;kv=None
            if a.arm=="repair":row["replays"]=[]
            limit=cap(len(src)) if fixed is None else len(fixed[q])
            require(1<=limit<=cap(len(src)) and (fixed is None or fixed[q][0]==token),"bad input history")
            for t,replaying in schedule(limit,a.arm=="repair"):
                if replaying and t==2:
                    # Views into the current live cache, not a saved healthy checkpoint.
                    require(all(k.shape[2]==4 for k,_,_,_ in kv),"wrong repair start")
                    old=kv
                    kv=tuple((k[:,:,:2],v[:,:,:2],ck,cv) for k,v,ck,cv in old)
                    require(all(x.data_ptr()==y.data_ptr() for new,prior in zip(kv,old)
                                for x,y in zip(new,prior)),"self prefix/cross cache was copied")
                    del old
                token=(row["steps"][t]["token"] if replaying else fixed[q][t] if fixed is not None else
                       cfg.decoder_start_token_id if t==0 else row["steps"][t-1]["pred"])
                require(type(token)==int and 0<=token<58101,"invalid consumed id")
                for meter in meters:
                    meter.update(step=-1 if replaying else t,asked=[],reads=[],uploads=[])
                out=net(encoder_outputs=encoded,decoder_input_ids=torch.tensor([[token]],device="cuda"),
                        past_key_values=kv,use_cache=True)
                kv=out.past_key_values;score=out.logits[0,0]
                require(score.is_cuda and score.dtype==torch.float32 and tuple(score.shape)==(58101,)
                        and torch.isfinite(score).all() and len(kv)==6,"invalid model output")
                state={k:[] for k in ("self","new","cross")}
                for layer in kv:
                    require(len(layer)==4 and all(z.is_cuda and z.dtype==torch.float32 and
                            tuple(z.shape)==(1,8,t+1 if j<2 else len(src),64) for j,z in enumerate(layer)),
                            "invalid live self/cross KV")
                    state["self"].append(tensor_digest(*layer[:2]))
                    state["new"].append(tensor_digest(*(z[:,:,-1:] for z in layer[:2])))
                    state["cross"].append(tensor_digest(*layer[2:]))
                calls=[]
                for p,meter in zip(projs,meters,strict=True):
                    require(len(meter["asked"])==1,"wrong number of projection calls")
                    band,skip=meter["asked"][0]
                    require(p.rows[-1][0:2]==[band,band],"changed selected band")
                    calls.append(dict(band=band,skip=skip,reads=meter["reads"],uploads=meter["uploads"]))
                pred=int(score.argmax())
                row["replays" if replaying else "steps"].append(dict(token=token,pred=pred,score=tensor_digest(score),
                                                                     calls=calls,**state))
                if not replaying and fixed is None and pred==cfg.eos_token_id:break
            row["guest_decode"]=read_bytes()-middle
            row["end_hidden"]=tensor_digest(hidden)
            rows.append(row)
    events=dict(x.split() for x in (cg/"memory.events").read_text().splitlines())
    require(events["oom"]==events["oom_kill"]=="0","OOM")
    return dict(arm=a.arm,history=a.pin,gpu=GPU,idle=idle,rows=rows,group=cg.name,
                boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                cap=4<<30,swap=0,peak=int((cg/"memory.peak").read_text()),
                device_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__,cuda=torch.version.cuda)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=("intact","early","late","matched","repair"))
    for key in ("six","me1","out","lib","unpack"):p.add_argument(key,type=Path)
    p.add_argument("--history",type=Path);p.add_argument("--pin")
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
