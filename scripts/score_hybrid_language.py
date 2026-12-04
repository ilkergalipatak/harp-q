"""G33: offline full causal graph, separate live trajectories for two frozen policies."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import score_gguf_control as graph
from audit_protected_train import TRAIN
from hybrid_language import select
from protected_documents import sealed_ids
from protected_rate import LayerBuyer
from run_protected_screen import FIT, QUOTAS, array
from screen_middle_purchase import (CENSUS, SIZE, Source, calibration, cgroup, check_idle,
    digest, expand, gpu_lock, pinned, verify_cuda_mask, write_array, write_json)

G30 = "c18190a05f9817fb5f8f0214183fca9a314f212ed141fcb648befc785addcc4b"
G32 = "08f28c52e136c35b1d2d37de0644694de2e606792e36485dedc85a34d742c0c6"
CAP = 229462016


def roles(x, weight):
    g, u = weight.reshape(8,2,128,4096).transpose(0,1).reshape(2,1024,4096)
    return x @ g.T, x @ u.T


class Engine:
    def __init__(self, arm, fixed, buyer, source, centers, flags):
        self.arm, self.fixed, self.buyer, self.source = arm, fixed, buyer, source
        self.centers, self.flags = centers, flags
        self.masks, self.pending = [], None

    def linear(self, name, x, unused):
        if name.endswith("mlp.up_proj"):
            expected, ptr, up = self.pending
            assert name == expected and x.data_ptr() == ptr
            self.pending = None
            return up
        if not name.endswith("mlp.gate_proj"):
            return F.linear(x, self.active[name])
        i = len(self.masks)
        assert name == f"model.layers.{i}.mlp.gate_proj" and x.shape == (16,63,4096)
        assert self.pending is None
        flat = x.reshape(-1,4096)
        mu = torch.from_numpy(self.centers[i].copy()).cuda()
        fl = torch.from_numpy(self.flags[i]).cuda()
        base, gates, ups, energy = [], [], [], []
        expected = []
        start = len(self.source.log)
        for j in range(14):
            k = 14*i+j
            p = self.source.get(k,0)
            m = None if i%2 else self.source.get(k,1)
            expected.extend((k,s,SIZE[s]) for s in range(1 if i%2 else 2))
            g,u = roles(flat, expand(p,mu,fl,m))
            base.append((p,m)); gates.append(g); ups.append(u)
            energy.append((F.silu(g)*u).double().square().sum(1))
        mask = select(self.arm, i, self.fixed, self.buyer, torch.stack(energy,1).cpu().numpy())
        self.masks.append(mask)
        for j in np.flatnonzero(mask.any(axis=0)):
            k = 14*i+int(j); s = 1 if i%2 else 2
            expected.append((k,s,SIZE[s]))
            p,m = base[j]; extra = self.source.get(k,s)
            high = expand(p,mu,fl,extra) if i%2 else expand(p,mu,fl,m,extra)
            g,u = roles(flat,high)
            buy = torch.from_numpy(mask[:,j].copy()).cuda()[:,None]
            gates[j] = torch.where(buy,g,gates[j]); ups[j] = torch.where(buy,u,ups[j])
        assert self.source.log[start:] == expected
        self.pending = (name.replace(".gate_proj",".up_proj"), x.data_ptr(),
                        torch.cat(ups,1).reshape(16,63,14336))
        return torch.cat(gates,1).reshape(16,63,14336)


def run(a):
    cg = cgroup(4)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    idle = check_idle(gpu); verify_cuda_mask(gpu)
    torch.cuda.set_per_process_memory_fraction((8<<30)/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    w = a.work
    ids = sealed_ids((w/"panel/seal.json").read_bytes(), a.seal, (w/"panel/ids.npy").read_bytes(),
        dict(train=TRAIN, previous_panel=G30, second_panel=G32, rule_sha256=a.rule, available_after_previous=62))
    pins = json.loads(pinned(a.fit/"fit.json", FIT))["arrays"]
    gain, mean, fixed, price = (array(a.fit,k,pins[k],(32,14)) for k in ("gain","energy","fixed","price"))
    assert fixed.dtype == bool and (price[::2]==987136).all() and (price[1::2]==1101824).all()
    buyer = LayerBuyer(gain, mean, QUOTAS, 1008) if a.arm=="hybrid" else None
    rows = json.loads(pinned(a.census,CENSUS))["records"]
    bank = graph.Weights(Path(os.environ["G"]), Path(os.environ["L"]))
    with closing(Source(rows,True)) as source:
        engine = Engine(a.arm, fixed, buyer, source, *calibration(Path(os.environ["P"])))
        net,state,order,shared,cfg = graph.anchor_skeleton(
            {n:{"shape":list(v[1])} for n,v in bank.spec.items() if not n.endswith(".weight")}, engine)
        for n in sorted(shared):
            parent,key = n.rsplit(".",1)
            setattr(net.get_submodule(parent),key,torch.nn.Parameter(bank.tensor(n),requires_grad=False))
        net.model.rotary_emb = graph.MistralRotaryEmbedding(cfg,device="cuda"); net.eval()
        layers = list(net.model.layers); norm = net.model.norm
        net.model.norm = torch.nn.Identity(); net.model.config.num_hidden_layers = 1
        hidden = net.model.embed_tokens(torch.from_numpy(ids[:,:-1].copy()).cuda())
        visits = []
        for i, layer in enumerate(layers):
            family = order[7*i:7*i+7]
            engine.active = {n:bank.tensor(n) for n in family if not n.endswith(("mlp.up_proj","mlp.gate_proj"))}
            net.model.layers = torch.nn.ModuleList([layer]); layer.self_attn.layer_idx = 0
            state.names.clear()
            result = net.model(inputs_embeds=hidden,use_cache=False)
            assert state.names == family and result.past_key_values is None and engine.pending is None
            visits.extend(family); hidden = result.last_hidden_state; del engine.active
            print(a.arm, "verified layer", i, flush=True)
        assert len(layers)==32 and len(visits)==224 and visits==order and len(bank.audit)==227
        if buyer is not None:
            buyer.finish()
        mask = np.stack(engine.masks,axis=1)
        assert mask.shape==(1008,32,14) and (mask[:,::2]==fixed[::2]).all()
        assert a.arm!="fixed" or (mask==fixed).all()
        for p,q in enumerate(QUOTAS):
            assert (mask[:,p::2].sum((1,2))==q).all()
        assert ((mask*price).sum((1,2))==CAP).all()
    losses, max_diff = [], 0.
    for i in range(16):
        logits = net.lm_head(norm(hidden[i])).double()
        labels = torch.from_numpy(ids[i,1:].copy()).cuda()
        nll = logits.logsumexp(1)-logits.gather(1,labels[:,None])[:,0]
        max_diff = max(max_diff,(nll-F.cross_entropy(logits,labels,reduction="none")).abs().max().item())
        losses.append(nll.cpu().numpy())
    loss = np.stack(losses)
    assert loss.shape==(16,63) and np.isfinite(loss).all() and loss.min()>=0 and max_diff<1e-10
    out = w/a.arm
    write_array(out/"loss.npy",loss); write_array(out/"mask.npy",mask)
    write_json(out/"result.json", dict(arm=a.arm,seal=a.seal,rule=a.rule,fit=FIT,gguf=graph.GG,lib=graph.LIB,
        loss=digest(out/"loss.npy"),mask=digest(out/"mask.npy"),layers=len(layers),projections=len(visits),
        common=len(bank.audit),targets=loss.size,cap=CAP,gpu=gpu,idle=idle,torch=str(torch.__version__),
        cuda=torch.version.cuda,nll_check=max_diff,packet_bytes=sum(b for _,_,b in source.log),
        stage_reads=[sum(s==j for _,s,_ in source.log) for j in range(3)],
        gpu_reserved=torch.cuda.max_memory_reserved(),host_peak=int((cg/"memory.peak").read_text())))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("work","fit","census"):
        ap.add_argument(key,type=Path)
    ap.add_argument("arm",choices=("fixed","hybrid")); ap.add_argument("rule"); ap.add_argument("seal")
    args=ap.parse_args()
    if not __debug__: raise RuntimeError("assertions required")
    with gpu_lock(os.environ["CUDA_VISIBLE_DEVICES"]), torch.inference_mode():
        run(args)
