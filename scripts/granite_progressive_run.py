"""One isolated full-model study arm, no non-selected expert in the demand namespace."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer,GraniteMoeConfig,GraniteMoeForCausalLM
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeRotaryEmbedding
from budget_scope import cgroup
from granite_bf16_control import GPU,PROMPTS
from granite_packet_device import PackedExperts
from granite_prefix_witness import SEAL,PANEL,read
from harpq.anchor_native import CompactReader
from harpq.granite_experts import expert_indices
from harpq.granite_progressive import CRC_LIB,dense_weight
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.publication_assets import GRANITE
from harpq.marian_assets import verify_asset


def create(a,depth,numerical=dense_weight):
    cfg=GraniteMoeConfig.from_pretrained(a.assets,local_files_only=True)
    cfg._attn_implementation="eager"
    if a.backend=="dense":
        model=GraniteMoeForCausalLM.from_pretrained(a.assets,local_files_only=True,
            use_safetensors=True,torch_dtype=torch.bfloat16,attn_implementation="eager").eval().cuda()
        if depth:
            for layer in model.model.layers:
                for part in ("input_linear","output_linear"):
                    weights=getattr(layer.block_sparse_moe,part).weight
                    for e in range(32):
                        w=weights[e].float().cpu().numpy()
                        weights[e].copy_(torch.from_numpy(numerical(w,depth)))
        return model
    if not depth or sha256_file(a.lib)!=CRC_LIB:raise ValueError("invalid packet run")
    seal=read(a.assets/"pack.json",SEAL)
    if sha256_file(a.assets/"shared.pt")!=seal["core"]:raise ValueError("shared core pin")
    reader=CompactReader(a.pack,seal["matrices"],checksum=native_checksum(a.lib))
    return from_reader(cfg,a.assets,reader,depth)


def from_reader(cfg,core,reader,depth):
    host=np.empty((8,reader.max_payload),"u1")
    with torch.device("meta"):model=GraniteMoeForCausalLM(cfg)
    model.model.rotary_emb=GraniteMoeRotaryEmbedding(cfg,device="cpu")
    for i,layer in enumerate(model.model.layers):
        for p in ("input","output"):setattr(layer.block_sparse_moe,p+"_linear",PackedExperts(reader,i,p,depth,host))
    state=torch.load(core/"shared.pt",weights_only=True,map_location="cpu")
    missing,extra=model.load_state_dict(state,assign=True,strict=False)
    if set(missing)!={"lm_head.weight"} or extra:raise ValueError("shared-only model inventory")
    model.tie_weights()
    return model.eval().cuda()


def greedy(model,tok,arm,out):
    traces=[[] for _ in range(24)];hooks=[]
    for i,layer in enumerate(model.model.layers):
        def hook(m,inp,o,i=i):
            ids=expert_indices(o[3])
            if ids!=sorted(o[4][0].topk(8).indices.tolist()):raise ValueError("router mismatch")
            traces[i].append(ids)
        hooks.append(layer.block_sparse_moe.router.register_forward_hook(hook))
    logits=[];inputs=[];generated=[]
    for text in PROMPTS:
        prompt=tok(text,add_special_tokens=False).input_ids;past=None;new=[]
        for j in range(len(prompt)+3):
            token=prompt[j] if j<len(prompt) else new[-1]
            z=model(input_ids=torch.tensor([[token]],device="cuda"),past_key_values=past,use_cache=True)
            past=z.past_key_values
            if past is None:raise ValueError("missing KV")
            x=z.logits[0,0].float().cpu().numpy()
            inputs.append(token);logits.append(x)
            if j>=len(prompt)-1:new.append(int(x.argmax()))
        generated.append(new)
    for h in hooks:h.remove()
    arr=np.stack(logits)
    if not np.isfinite(arr).all():raise ValueError("nonfinite logits")
    np.save(out/"greedy.npy",arr,allow_pickle=False)
    io=[]
    if arm=="stream":
        for layer in model.model.layers:
            io.append([getattr(layer.block_sparse_moe,p+"_linear").trace for p in ("input","output")])
    return dict(greedy=sha256_file(out/"greedy.npy"),inputs=inputs,generated=generated,routes=traces,io=io)


def score(model,panel,out,pin=PANEL,windows=128):
    ids=np.asarray(read(panel,pin)["rows"],dtype="i8")
    if ids.shape!=(windows,65):raise ValueError("wrong quality panel")
    loss=[];routes=[];pred=[]
    for row in ids:
        t=torch.from_numpy(row).cuda()
        y=model(input_ids=t[:-1][None],use_cache=False,output_router_logits=True)
        logits=y.logits[0].double()
        loss.append(F.cross_entropy(logits,t[1:],reduction="none").cpu().numpy())
        pred.append(logits.argmax(dim=1).cpu().numpy().astype("i4"))
        routes.append(torch.stack([z.topk(8,dim=1).indices.sort(dim=1).values for z in y.router_logits],
                                  dim=1).byte().cpu().numpy())
    with (out/"quality.npz").open("xb") as f:
        np.savez(f,loss=np.stack(loss),pred=np.stack(pred),routes=np.stack(routes))
    return sha256_file(out/"quality.npz")


@torch.inference_mode()
def run(a):
    cgroup(6);torch.set_num_threads(2)
    if (os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU or torch.cuda.device_count()!=1 or
            torch.cuda.get_device_name(0)!="NVIDIA GeForce RTX 4090"):raise ValueError("physical GPU 0")
    for name,spec in GRANITE[2].items():
        if a.backend=="dense" or not name.endswith(".safetensors"):verify_asset(a.assets/name,*spec)
    tok=AutoTokenizer.from_pretrained(a.assets,local_files_only=True,trust_remote_code=False)
    model=create(a,a.depth);params=sum(p.numel() for p in model.parameters())
    res=greedy(model,tok,a.backend,a.out)
    res.update(depth=a.depth,backend=a.backend,seal=SEAL,panel=PANEL,gpu=GPU,resident_params=params,
               torch=torch.__version__,greedy_peak_allocated=torch.cuda.max_memory_allocated())
    if a.backend=="dense":res["quality"]=score(model,a.panel,a.out)
    with (a.out/"result.json").open("x") as f:json.dump(res,f,sort_keys=True)
    print(a.backend,a.depth,len(res["inputs"]),sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("backend",choices=("dense","stream"))
    p.add_argument("depth",type=int,choices=(0,2,3))
    for k in ("assets","out"):p.add_argument(k,type=Path)
    for k in ("panel","pack","lib"):p.add_argument("--"+k,type=Path)
    run(p.parse_args())
