"""Full 24-layer Granite: original vs expert-demand BF16, not quantized or timed."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, GraniteMoeConfig, GraniteMoeForCausalLM
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeRotaryEmbedding
from budget_scope import cgroup
from harpq.granite_experts import expert_indices, offsets, tensor_bytes
from harpq.integrity import sha256_file
from harpq.marian_assets import verify_asset
from harpq.publication_assets import GRANITE
from run_marian_bands import GPU

PROMPTS = ("The library opens at", "Water freezes when")


def load_tensor(assets, row, expert=None):
    data = tensor_bytes(assets,row,expert)
    if sha256(data).hexdigest()!=row[3][0 if expert is None else expert]:
        raise ValueError("publisher tensor slice changed")
    shape = row[2] if expert is None else row[2][1:]
    return torch.frombuffer(bytearray(data),dtype=torch.bfloat16).reshape(shape)


class Demand(nn.Module):
    def __init__(self,assets,entry):
        super().__init__()
        self.assets,self.entry,self.trace=assets,entry,[]

    def forward(self,inputs,sizes):
        ids=expert_indices(sizes)
        if tuple(inputs.shape)!=(8,self.entry[2][-1]) or not inputs.is_cuda:
            raise ValueError("expected one token on GPU")
        used=[]; results=[]
        for j,e in enumerate(ids):
            weight=load_tensor(self.assets,self.entry,e).to(inputs.device)
            results.append(F.linear(inputs[j:j+1],weight))
            used.append([e,*offsets(self.entry[1],self.entry[2],e)])
        self.trace.append(used)
        return torch.cat(results)


@torch.inference_mode()
def run(a):
    cgroup(6)
    if (os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU or torch.cuda.device_count()!=1 or
            torch.cuda.get_device_name(0)!="NVIDIA GeForce RTX 4090"):
        raise RuntimeError("GPU 0 required")
    if sha256_file(a.index)!=a.pin:
        raise ValueError("inventory pin")
    inv=json.loads(a.index.read_bytes())
    if inv["revision"]!=GRANITE[1]:
        raise ValueError("checkpoint revision")
    for name,spec in GRANITE[2].items():
        if not name.endswith(".safetensors"):
            verify_asset(a.assets/name,*spec)
    tok=AutoTokenizer.from_pretrained(a.assets,local_files_only=True,trust_remote_code=False)
    cfg=GraniteMoeConfig.from_pretrained(a.assets,local_files_only=True)
    if (cfg.num_hidden_layers,cfg.num_experts_per_tok,cfg.num_local_experts)!=(24,8,32):
        raise ValueError("Granite model mismatch")
    cfg._attn_implementation="eager"
    if a.arm=="original":
        model=GraniteMoeForCausalLM.from_pretrained(a.assets,local_files_only=True,use_safetensors=True,
                                                     attn_implementation="eager",torch_dtype=torch.bfloat16)
    else:
        with torch.device("meta"):
            model=GraniteMoeForCausalLM(cfg)
        model.model.rotary_emb=GraniteMoeRotaryEmbedding(cfg,device="cpu")
        rows=inv["tensors"]; consumed=set()
        for i,layer in enumerate(model.model.layers):
            for name in ("input_linear","output_linear"):
                k=f"model.layers.{i}.block_sparse_moe.{name}.weight"
                setattr(layer.block_sparse_moe,name,Demand(a.assets,rows[k]));consumed.add(k)
        shared={k:load_tensor(a.assets,v) for k,v in rows.items() if k not in consumed}
        missing,extra=model.load_state_dict(shared,assign=True,strict=False)
        if set(missing)!={"lm_head.weight"} or extra:
            raise ValueError(f"unexpected core inventory: {missing}, {extra}")
        model.tie_weights();del shared
        if any(p.is_meta for p in [*model.parameters(),*model.buffers()]):
            raise ValueError("uninitialized shared state")
    # Match reference buffer precision as well as parameter precision.
    model.eval().to("cuda")
    pars=sum(p.numel() for p in model.parameters())
    traces=[[] for _ in range(24)]
    for i,layer in enumerate(model.model.layers):
        def hook(mod, args, out, i=i):
            actual=expert_indices(out[3])
            if actual!=sorted(out[4][0].topk(8).indices.tolist()):
                raise ValueError("top-k differs from executed expert sizes")
            traces[i].append(actual)
        layer.block_sparse_moe.router.register_forward_hook(hook)
    ids=[];generated=[];all_logits=[]
    for text in PROMPTS:
        prompt=tok(text,add_special_tokens=False).input_ids
        past=None; new=[]
        for j in range(len(prompt)+3):
            token=prompt[j] if j<len(prompt) else new[-1]
            out=model(input_ids=torch.tensor([[token]],device="cuda"),past_key_values=past,use_cache=True)
            past=out.past_key_values
            if past is None:
                raise ValueError("no active KV")
            logit=out.logits[0,0].float().cpu().numpy()
            if not np.isfinite(logit).all():raise ValueError("nonfinite output")
            ids.append(token);all_logits.append(logit)
            if j>=len(prompt)-1:new.append(int(logit.argmax()))
        generated.append(new)
    physical=[]
    if a.arm=="demand":
        for i,layer in enumerate(model.model.layers):
            blocks=[]
            for proj in (layer.block_sparse_moe.input_linear,layer.block_sparse_moe.output_linear):
                if [[x[0] for x in r] for r in proj.trace]!=traces[i]:
                    raise ValueError("read set differs from live router")
                blocks.append(proj.trace)
            physical.append(blocks)
    with (a.out/"logits.npy").open("xb") as f:np.save(f,np.stack(all_logits),allow_pickle=False)
    result=dict(arm=a.arm,pin=a.pin,gpu=GPU,ids=ids,generated=generated,routes=traces,
                extents=physical,logits=sha256_file(a.out/"logits.npy"),resident_params=pars,
                torch=torch.__version__,peak_allocated=torch.cuda.max_memory_allocated())
    with (a.out/"result.json").open("x") as f:json.dump(result,f,sort_keys=True)
    print(a.arm,len(ids),pars,sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("arm",choices=("original","demand"))
    for k in ("assets","index","out"):p.add_argument(k,type=Path)
    p.add_argument("pin");run(p.parse_args())
