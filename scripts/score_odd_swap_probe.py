"""G34: exhaustive odd within-layer substitutions; never accepts a document/panel path."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch as t
import torch.nn.functional as F
from transformers.models.mistral import modeling_mistral as hf
import score_gguf_control as graph
from odd_swap_probe import roster
from run_protected_screen import FIT, array
from screen_middle_purchase import (CENSUS, GPU, SIZE, Source, calibration, cgroup, check_idle,
    digest, expand, gpu_lock, pinned, verify_cuda_mask, write_json, write_array)

ACT = "f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5"
OLD = "3cc4bb6201e2f12c87e490ed4b51bf6e4bca0eb340c9b0423c6207e485894778"
CAP = 229462016


def weights(i, fixed, both, source, cent, flags):
    mu=t.from_numpy(cent[i].copy()).cuda(); fl=t.from_numpy(flags[i]).cuda()
    chosen=t.empty((2,14336,4096),device="cuda",dtype=t.float32)
    extra=t.empty_like(chosen) if both else None
    for j,paid in enumerate(fixed[i]):
        k=14*i+j; p=source.get(k,0)
        m=source.get(k,1) if not i%2 else None
        for high,out in ((paid,chosen),(not paid,extra)):
            if out is None: continue
            if high:
                w=expand(p,mu,fl,source.get(k,1)) if i%2 else expand(p,mu,fl,m,source.get(k,2))
            else:
                w=expand(p,mu,fl,m)
            out[:,j*1024:(j+1)*1024].copy_(w.reshape(8,2,128,4096).transpose(0,1).reshape(2,1024,4096))
    return chosen,extra


class Engine:
    capture=False
    patch=None

    def linear(self,name,x,unused):
        y=F.linear(x,self.active[name])
        if name.endswith(("mlp.gate_proj","mlp.up_proj")):
            role=int(name.endswith("up_proj"))
            if self.capture and not role: self.gate_input=x
            if self.patch is not None:
                p,d,r=self.patch
                for j in (d,r):
                    sl=slice(j*1024,(j+1)*1024)
                    y[:,p,sl]=F.linear(x[:,p],self.extra[role,sl])
        elif self.capture and name.endswith("mlp.down_proj"):
            self.product=x
        return y


def get_loss(hidden,head,norm,labels):
    scores=[]
    for row,truth in zip(hidden,labels,strict=True):
        x=head(norm(row)).double()
        loss=x.logsumexp(-1)-x.gather(1,truth[:,None])[:,0]
        assert (loss-F.cross_entropy(x,truth,reduction="none")).abs().max()<1e-10
        scores.append(loss.cpu().numpy())
    return np.stack(scores)


def isolated_attention(keys,values):
    """Keep ordinary eager length, ordering and batch. Only self K/V can differ per query."""
    def attention(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
        assert not module.training and dropout==0. and attention_mask is not None
        repeat=lambda x: hf.repeat_kv(x,module.num_key_value_groups)
        score=query @ repeat(keys).transpose(2,3)
        changed=query @ repeat(key).transpose(2,3)
        score.diagonal(dim1=2,dim2=3).copy_(changed.diagonal(dim1=2,dim2=3))
        prob=(score*scaling+attention_mask[:,:,:,:keys.shape[2]]).softmax(-1,dtype=t.float32)
        # Only the diagonal value term differs from the fixed-prefix product.
        base=prob @ repeat(values)
        out=base+prob.diagonal(dim1=2,dim2=3)[...,None]*repeat(value-values)
        return out.transpose(1,2).contiguous(),prob
    return attention


def run(a):
    assert os.environ["CUDA_VISIBLE_DEVICES"]==GPU and __debug__
    cg=cgroup(4); idle=check_idle(GPU); verify_cuda_mask(GPU)
    t.cuda.set_per_process_memory_fraction((12<<30)/t.cuda.get_device_properties(0).total_memory)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=t.backends.cudnn.allow_tf32=False
    history=a.root/"mistral-refinement-regret-v1"
    rec=json.loads(pinned(history/"pair-stripe.QIsoyn/act/result.json",ACT))
    assert rec["inputs"]==OLD
    ids=np.frombuffer(pinned(history/"block-fit-inputs.i64",OLD),"<i8").reshape(32,64)[:16].copy()
    assert ids.min()>=0 and ids.max()<32000
    fit=json.loads(pinned(a.fit/"fit.json",FIT))["arrays"]
    fixed,price=(array(a.fit,k,fit[k],(32,14)) for k in ("fixed","price"))
    cases=roster(fixed,price)
    assert [sum(i==b for i,_,_ in cases) for b in (1,13)]==[40,33] and len(cases)==73
    assert (price[1::2]==1101824).all() and (fixed*price).sum()==CAP
    for i,d,r in cases:
        mask=fixed.copy(); mask[i,d]=False; mask[i,r]=True
        assert (mask!=fixed).sum()==2 and (mask*price).sum()==CAP
    rows=json.loads(pinned(a.census,CENSUS))["records"]
    assert [r["k"] for r in rows]==list(range(448))
    cent,flags=calibration(Path(os.environ["P"]))
    bank=graph.Weights(Path(os.environ["G"]),Path(os.environ["L"]))
    e=Engine()
    net,state,order,shared,cfg=graph.anchor_skeleton(
        {n:{"shape":list(v[1])} for n,v in bank.spec.items() if not n.endswith(".weight")},e)
    for n in sorted(shared):
        parent,k=n.rsplit(".",1)
        setattr(net.get_submodule(parent),k,t.nn.Parameter(bank.tensor(n),requires_grad=False))
    net.model.rotary_emb=graph.MistralRotaryEmbedding(cfg,device="cuda"); net.eval()
    layers=list(net.model.layers); norm=net.model.norm
    net.model.norm=t.nn.Identity(); net.model.config.num_hidden_layers=1
    full=net.model.embed_tokens(t.from_numpy(ids[:,:-1].copy()).cuda())
    labels=t.from_numpy(ids[:,1:].copy()).cuda()
    actual=[full]; witness={b:full for b in (1,13)}; sse=[]; case_order=[]
    probes={b:(next(c for c in cases if c[0]==b),p) for b,p in ((1,31),(13,62))}
    with closing(Source(rows,True)) as source:
        for i,layer in enumerate(layers):
            family=order[7*i:7*i+7]
            here=[c for c in cases if c[0]==i]
            e.active={n:bank.tensor(n) for n in family if not n.endswith(("mlp.gate_proj","mlp.up_proj"))}
            chosen,e.extra=weights(i,fixed,bool(here),source,cent,flags)
            gate,up,down=family[-3:]
            assert gate.endswith("gate_proj") and up.endswith("up_proj") and down.endswith("down_proj")
            e.active[gate],e.active[up]=chosen
            net.model.layers=t.nn.ModuleList([layer]); layer.self_attn.layer_idx=0
            def forward(x,**kwargs):
                state.names.clear()
                y=net.model(inputs_embeds=x,**kwargs)
                assert state.names==family
                return y
            # The real prefix cache is built only on the unchanged fixed trajectory.
            skip=[]
            hook=layer.post_attention_layernorm.register_forward_pre_hook(lambda mod,args: skip.append(args[0]))
            e.capture=bool(here)
            base=forward(full,use_cache=True)
            hook.remove(); e.capture=False
            full=base.last_hidden_state
            keys,values=base.past_key_values[0]
            assert keys.shape==values.shape==(16,8,63,128)
            # Distinct changed query positions cannot attend to one another.
            with patch.object(hf,"eager_attention_forward",isolated_attention(keys,values)):
                for j,h in enumerate(actual):
                    actual[j]=forward(h,use_cache=False).last_hidden_state
            if here:
                alt=[]; gaps=[]
                for j in range(14):
                    sl=slice(j*1024,(j+1)*1024)
                    g,u=e.extra[:,sl]
                    product=F.silu(F.linear(e.gate_input,g))*F.linear(e.gate_input,u)
                    alt.append(product); gaps.append((product.double()-e.product[:,:,sl].double()).square().sum(-1))
                assert len(skip)==1
                for case in here:
                    _,d,r=case; z=e.product.clone()
                    for j in (d,r): z[:,:,j*1024:(j+1)*1024]=alt[j]
                    actual.append(skip[0]+F.linear(z,e.active[down]))
                    sse.append((gaps[d]-gaps[r]).cpu().numpy().T)
                    case_order.append(case)
                del alt,gaps,e.product,e.gate_input,z
            # Independent conventional causal graph: edit gate and up, one position only.
            for b,(case,p) in probes.items():
                if i<b: witness[b]=full; continue
                if i==b: e.patch=(p,*case[1:])
                witness[b]=forward(witness[b],use_cache=False).last_hidden_state
                e.patch=None
            del chosen,e.active,e.extra,base
            print("verified layer",i,"independent branches",len(actual)-1,flush=True)
        assert case_order==cases and len(layers)==32 and len(bank.audit)==227 and len(actual)==74
        baseline=get_loss(full,net.lm_head,norm,labels)
        losses=np.stack([get_loss(x,net.lm_head,norm,labels) for x in actual])
        null_err=float(abs(losses[0]-baseline).max())
        errors={}
        for b,(case,p) in probes.items():
            single=get_loss(witness[b],net.lm_head,norm,labels)
            assert abs(single[:,:p]-baseline[:,:p]).max()<5e-5
            errors[b]=float(abs((single-baseline)[:,p]-(losses[1+cases.index(case)]-losses[0])[:,p]).max())
        assert max([null_err,*errors.values()])<5e-5,(null_err,errors)
    delta=(losses[1:]-losses[0]).transpose(0,2,1)
    local=np.stack(sse)
    assert delta.shape==local.shape==(73,63,16) and np.isfinite(delta).all() and np.isfinite(local).all()
    out=a.out
    arrays={}
    for k,v in (("sse",local),("all_nll",losses),("full_nll",baseline),("cases",np.asarray(cases,"<i8"))):
        path=out/(k+".npy"); write_array(path,v); arrays[k]=digest(path)
    write_json(out/"receipt.json",dict(arrays=arrays,gpu=GPU,idle=idle,torch=str(t.__version__),cuda=t.version.cuda,
        fit=FIT,census=CENSUS,gguf=graph.GG,input_file=OLD,first16=sha256(ids.tobytes()).hexdigest(),
        teacher_receipt=ACT,cap=CAP,odd_price=1101824,targets=1008,comparisons=int(delta.size),
        source_sha256=digest(out/"source.sha256"),native_lib=graph.LIB,common=len(bank.audit),layers=len(layers),
        stages=[sum(s==j for _,s,_ in source.log) for j in range(3)],null_err=null_err,witness_errors=errors,
        host_peak=int((cg/"memory.peak").read_text()),gpu_reserved=t.cuda.max_memory_reserved()))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for k in ("root","fit","census","out"): ap.add_argument(k,type=Path)
    a=ap.parse_args()
    with gpu_lock(GPU),t.inference_mode(): run(a)
