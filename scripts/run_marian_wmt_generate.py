"""Sealed, offline, batch-one Marian WMT greedy controls and physical refinement."""
import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import MarianConfig, MarianMTModel

from audit_marian_bands import SEAL, read
from audit_marian_wmt_teacher import CAL, PANEL
from budget_scope import cgroup
from harpq.integrity import sha256_file
from harpq.marian_audit import audit_reads
from harpq.marian_generate import cap, free_decode
from harpq.marian_band_cache import receipt
from harpq.marian_cache_clock import order, visits, timed_decoder, policy_schedule
from harpq.mistral_packing import native_checksum
from prepare_marian_bands import save
from run_marian_bands import GPU, Projection, checked

VIEWS = {"teacher-stream":"f4a0cd771b10a72b3a0ff51b447238c7d01622fcb10031ad41da4f32b999f8b1",
         "free":"f7cd7ed508850d7ea032d4f46142778ff8733bcdb0fcb55d591b8e9097dfa606"}
LIB = "5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c"


class Oracle(nn.Module):
    """GPU-resident independent dense controls only. No access to pack files."""
    def __init__(self, arm, layer, bias, weights, seal, fixed):
        super().__init__()
        def load(tag):
            name = f"{tag}-{layer}.npy"
            return torch.from_numpy(np.load(checked(weights/name,seal["oracle"][name]),allow_pickle=False))
        self.bias, self.arm, self.bands = bias, arm, []
        base = load("original" if arm=="fp32" else "w6" if arm=="full" else "w4")
        if arm in ("static","dynamic"):
            high = load("w6")
            bank = []
            for b in range(8) if arm=="dynamic" else (fixed,):
                w=base.clone(); sl=slice(256*b,256*(b+1)); w[:,sl]=high[:,sl]
                bank.append(w)
            base = torch.stack(bank) if arm=="dynamic" else bank[0]
        self.register_buffer("w",base)

    def forward(self,x):
        if x.shape != (1,1,2048):
            raise ValueError("not batch-one decode")
        if self.arm == "dynamic":
            b = int(x.reshape(8,256).double().square().sum(1).argmax())
            self.bands.append(b)
            return F.linear(x, self.w[b], self.bias)
        return F.linear(x, self.w, self.bias)


@torch.inference_mode()
def run(a):
    cg=cgroup(4)
    if (os.environ.get("CUDA_VISIBLE_DEVICES")!=GPU or torch.cuda.device_count()!=1
            or torch.cuda.get_device_name(0)!="NVIDIA GeForce RTX 4090"):
        raise RuntimeError("isolated GPU 0 required")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    teacher = a.arm == "teacher-stream"
    physical = teacher or a.arm == "stream"
    if a.cache and not physical:
        raise ValueError("only the physical band path supports a cache")
    policy=a.policy_period is not None
    clock=a.clock_period is not None
    phase=getattr(a,'phase_period',None)
    split=getattr(a,'split_fetch',False)
    if split and phase is None:raise ValueError('split fetch requires a standalone phase traversal')
    if phase is not None and (not teacher or a.cache!='wide' or policy or clock or a.static_control):
        raise ValueError('phase diagnostics require the standalone wide teacher')
    fenced=phase in (1,2)
    if clock and (not physical or (a.cache or "zero")!=order(a.clock_period)):
        raise ValueError("wrong clock path or period")
    folded=a.static_control=="folded"
    if policy and (not physical or clock or a.static_control=="cached" or
                   policy_schedule(a.policy_period)[0]!=("folded" if folded else a.cache)):
        raise ValueError("wrong paired policy clock")
    if a.static_control and (not physical or clock or (folded==bool(a.cache))):
        raise ValueError("static admission needs either code slots or exactly one resident matrix")
    view_pin = VIEWS["teacher-stream" if teacher else "free"]
    view = read(a.view, view_pin)
    rows = view["rows"]
    keys = {"src","id","tgt"} if teacher else {"src","id"}
    if view["panel"] != PANEL or len(rows)!=256 or any(set(r)!=keys for r in rows):
        raise ValueError("wrong view")
    seal = read(a.core/"seal.json", SEAL)
    fixed = read(a.cal,CAL)["fixed"]
    cfg = MarianConfig.from_json_file(checked(a.core/"config.json",seal["config"]))
    model = MarianMTModel(cfg).eval()
    state = torch.load(checked(a.core/"shared.pt",seal["shared"]),weights_only=True,map_location="cpu")
    missing, extra = model.load_state_dict(state,strict=False)
    if extra or set(missing)!={f"model.decoder.layers.{i}.fc2.weight" for i in range(6)}:
        raise ValueError("shared core contains incorrect weights")
    del state
    checksum = native_checksum(checked(a.lib, LIB)) if physical else None
    if policy:
        torch.cuda.synchronize()
        setup_start=time.perf_counter_ns()
    unpack=None
    if getattr(a,'unpack_lib',None) is not None:
        if not policy or folded or a.cache!='wide' or not a.unpack_sha:
            raise ValueError('unpack experiment requires the physical wide policy clock')
        from harpq.marian_unpack import Unpack
        unpack=Unpack(checked(a.unpack_lib,a.unpack_sha))
    projs = []
    for i,layer in enumerate(model.model.decoder.layers):
        if folded:
            from marian_static_projection import FoldedProjection
            p=FoldedProjection(a.weights,i,layer.fc2.bias,seal,fixed[i],checksum)
        elif physical:
            kind="fixed-code-cache" if a.static_control=="cached" else "dynamic"
            args=(SimpleNamespace(weights=a.weights,arm=kind), i, layer.fc2.bias, seal, fixed[i])
            if a.cache:
                if fenced:from marian_phase_projection import FencedProjection as CachedProjection
                else:from marian_cached_projection import CachedProjection
                p=CachedProjection(*args,a.cache,**({'split_fetch':True} if fenced and split else {}))
            else:p=Projection(*args)
            p.reader.checksum = checksum
            if unpack is not None:p.expand_selected=unpack
        else:
            p = Oracle(a.arm,i,layer.fc2.bias,a.weights,seal,fixed[i])
        layer.fc2 = p
        projs.append(p)
    model.cuda()
    parts, batch, warmups = [], [], []
    warm,measured=visits(rows,a.clock_period) if clock else ([],rows)
    if phase is not None:
        from harpq.marian_phase import phase_view
        warm,measured,_=phase_view(rows,phase);clock=True
    if policy:
        torch.cuda.synchronize()
        setup_end=time.perf_counter_ns()
        warm,measured=rows[:2],rows[::-1] if policy_schedule(a.policy_period)[1] else rows
        clock=True
    if clock:
        torch.cuda.synchronize()
        period_start=time.perf_counter_ns()
    for ordinal, row in enumerate(warm+measured,1):
        index=ordinal-len(warm)
        if clock:
            torch.cuda.synchronize()
            begin=time.perf_counter_ns()
        if a.cache:
            for p in projs:p.tags.reset()
        enc = model.model.encoder(input_ids=torch.tensor([row["src"]],device="cuda"))
        kv, loss = None, []
        def step(token):
            nonlocal kv
            o=model(encoder_outputs=enc,decoder_input_ids=torch.tensor([[token]],device="cuda"),
                    past_key_values=kv,use_cache=True)
            kv=o.past_key_values
            v=o.logits[0,0]
            if kv is None or not torch.isfinite(v).all():
                raise ValueError("invalid decoder state")
            if teacher:
                loss.append(float(v.double().logsumexp(0)-v[row["tgt"][len(loss)]].double()))
            return int(v.argmax())
        if clock:
            torch.cuda.synchronize()
            calls=[]
            step=timed_decoder(step,calls,torch.cuda.synchronize,time.perf_counter_ns)
        if teacher:
            ids=[step(t) for t in [cfg.decoder_start_token_id,*row["tgt"][:-1]]]
            capped=False
        else:
            ids,capped=free_decode(step,cfg.decoder_start_token_id,cfg.eos_token_id,cap(len(row["src"])))
        if clock:end=time.perf_counter_ns()
        entry=dict(id=row["id"],ids=ids,capped=capped)
        if fenced:
            if any(len(p.samples)!=len(ids) for p in projs):raise ValueError('incomplete phase samples')
            entry['phase']=[list(pos) for pos in zip(*(p.samples for p in projs),strict=True)]
            for p in projs:p.samples.clear()
            if split:
                entry['fetch_records']=[list(p.fetch_records) for p in projs]
                for p in projs:p.fetch_records.clear()
        if clock:entry["clock"]=dict(begin=begin,end=end,calls=calls)
        if teacher:
            entry["loss"]=loss
        if folded:
            entry["resident_calls"]=[p.calls for p in projs]
            if entry["resident_calls"]!=[len(ids)]*6:raise ValueError("missing fixed projection execution")
            for p in projs:p.calls=0
        elif physical:
            traces=[p.rows for p in projs]
            bands=[[t[1] for t in layer] for layer in traces]
            if a.cache:
                require_shape=(len(ids),6)
                chosen=np.asarray(bands,dtype="u1").T
                if chosen.shape!=require_shape or any(len(p.events)!=len(ids) for p in projs):
                    raise ValueError("incomplete cache witness")
                events=(p.events[t] for t in range(len(ids)) for p in projs)
                entry.update(receipt(chosen.tobytes(),events))
                for p in projs:p.events.clear()
            else:entry["file_h2d"]=audit_reads("dynamic",traces,len(ids),fixed)
            for p in projs:
                p.rows.clear()
        elif a.arm=="dynamic":
            bands=[p.bands.copy() for p in projs]
            for p in projs:
                p.bands.clear()
        if (physical and not folded) or a.arm=="dynamic":
            entry["bands"]=np.asarray(bands,dtype="u1").T.tobytes().hex()
        if index<=0:
            warmups.append(entry)
            continue
        batch.append(entry)
        if index%16==0:
            path=a.out/f"part-{index:03}.json"
            save(path,batch)
            parts.append(sha256_file(path))
            print(a.arm,index,"/",len(measured),flush=True)
            batch=[]
    manifest=dict(arm=a.arm,parts=parts,panel=PANEL,view=view_pin,core=SEAL,
                  cal=CAL,gpu=GPU,torch=torch.__version__,streamed=physical,teacher=teacher)
    if a.cache or clock or folded:
        retained=([sum(p.device_codes.nbytes for p in projs),sum(p.host.nbytes for p in projs)]
                  if a.cache else [0,0])
        manifest.update(cache=a.cache or ("folded" if folded else "zero"),retained_gpu_host_bytes=retained,
            group=cg.name,host_cap=int((cg/"memory.max").read_text()),swap=int((cg/"memory.swap.max").read_text()),
            peak=int((cg/"memory.peak").read_text()),events=(cg/"memory.events").read_text(),
            torch_peak=torch.cuda.max_memory_allocated())
    if clock:
        manifest.update(clock_period=a.clock_period,clock_window=[period_start,time.perf_counter_ns()],
                        warmups=warmups)
    if a.static_control:
        manifest.update(static_control=a.static_control,fixed=fixed)
        if folded:manifest["admission"]=[p.admission for p in projs]
    if policy:manifest.update(policy_period=a.policy_period,setup_window=[setup_start,setup_end])
    if unpack is not None:manifest.update(unpack_sha=a.unpack_sha,unpack_calls=unpack.calls)
    if phase is not None:manifest.update(phase_period=phase,fenced=fenced)
    if split:manifest['split_fetch']=True
    save(a.out/"manifest.json",manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=("fp32","w4","full","static","dynamic","stream","teacher-stream"))
    for name in ("view","core","weights","cal","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--lib",type=Path)
    p.add_argument("--cache",choices=("narrow","wide"))
    p.add_argument("--clock-period",type=int,choices=range(9))
    p.add_argument("--policy-period",type=int,choices=range(4))
    p.add_argument("--phase-period",type=int,choices=range(4))
    p.add_argument("--split-fetch",action="store_true")
    p.add_argument("--unpack-lib",type=Path)
    p.add_argument("--unpack-sha")
    p.add_argument("--static-control",choices=("cached","folded"))
    run(p.parse_args())
