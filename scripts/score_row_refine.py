"""Collect paired local fourth-stage corrections on the frozen real Mistral route (not serving)."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess

import numpy as np

from budget_scope import save
from embedding_row_pilot import WEIGHTS, require
from harpq.chunk_container import ChunkedContainerReader
from harpq.group_balance import CAL_SHA
from harpq.repaired_envelope import DEMAND_TABLE, PACKAGE
from harpq.row_refine import row_prices
from mistral_mlp_budget import route
from mlp_stream_pilot import PANEL, PROOF, SUMMARY, bound, read, write_scores
from packet_clock import PINS, check_builds, library


WITNESS=((0,0),(31,55),(32,0),(95,55))


def prices():
    groups=defaultdict(list)
    with ChunkedContainerReader(WEIGHTS/'weights',trusted_demand_sha256=DEMAND_TABLE) as rd:
        for r in rd.records:
            m=r.metadata;n=m['matrix_id']
            if r.stage!=3 or not n.endswith('.mlp.down_proj'):continue
            layout=rd.layout(n)
            require(layout.original_shape==(4096,14336) and layout.stage_count==4,'wrong projection')
            groups[n].append((m['tile_row'],m['chunk_index']%layout.chunks_per_row,r.length))
    out=[row_prices(groups[f'model.layers.{i}.mlp.down_proj'],32) for i in range(32)]
    require(len(groups)==32 and all(p==out[0] for p in out),'different layer bills')
    return out[0]


def run(a):
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip(),'GPU busy')
    check_builds(a.matched);bound(WEIGHTS/'receipt.json',PACKAGE)
    panel=read(bound(a.hold/'inputs/protocol.json',PANEL))
    proof=read(bound(a.hold/'proof.json',PROOF));summary=read(bound(a.hold/'scores/summary.json',SUMMARY))
    require(proof['source']==SUMMARY and proof['gate']['pass'] and panel['model']==summary['package']==PACKAGE,
            'heldout origin changed')
    train=np.load(bound(a.cal,CAL_SHA),allow_pickle=False)
    test=np.load(bound(a.hold/'inputs/ids.npy',panel['files']['ids']),allow_pickle=False)
    require(train.dtype==test.dtype==np.int64 and train.shape==(32,65) and test.shape==(64,65),'corpus shape')
    require(len({tuple(row) for row in np.concatenate((train,test))})==96,'duplicate windows')
    ids=np.concatenate((train,test))[:,:-1].copy()
    require(ids.min()>=0 and ids.max()<32000,'corpus IDs')
    reference=np.load(bound(a.hold/'scores/down.npy',summary['files']['down']),mmap_mode='r',allow_pickle=False)
    require(reference.shape==(64,64,32000) and reference.dtype==np.float32,'reference shape')
    a.out.mkdir(mode=0o700);bill=prices();print('index bill',bill,flush=True)
    device_settings();device=torch.cuda.get_device_name()
    require(device=='NVIDIA GeForce RTX 4090','wrong device')
    layers={}
    with torch.inference_mode():
        net,state,order=build(WEIGHTS,True,None,library(a.matched,'generic'))
        oracle=state.one_matrix
        class Project(torch.nn.Module):
            def __init__(self,name):
                super().__init__();self.name=name
            def forward(self,x):
                n=self.name;state.names.append(n);part=n.rsplit('.',1)[1]
                (_,split,cold),(_,end,late)=route('down',part)
                y0=oracle.linear(n,x[:,:split],cold);warm=x[:,split:end];y8=oracle.linear(n,warm,late)
                if part=='down_proj':
                    layer=int(n.split('.')[2])
                    require(late==4 and warm.shape==(96,56,14336) and layer not in layers,'wrong input')
                    weight=oracle.weight_buffer[:4096*14336].view(4096,14336)
                    dw=weight.clone();y6=oracle.linear(n,warm,3)
                    d=dw.sub_(weight).square_().view(32,128,14336).sum(1)
                    table=(d/d.max()).half().contiguous()
                    energy=(y8-y6).view(96,56,32,128).square().sum(-1)
                    pred=warm.square()@table.float().T
                    path=a.out/str(layer);path.mkdir()
                    def probe(t):return torch.stack([t[i,j] for i,j in WITNESS])
                    data=dict(energy=energy,pred=pred,table=table,x=probe(warm),y8=probe(y8),y6=probe(y6))
                    layers[layer]={k:write_scores(path/(k+'.npy'),v.cpu().numpy()) for k,v in data.items()}
                    print('captured',layer,flush=True)
                return torch.cat((y0,y8),dim=1)
        for n in order:
            parent,part=n.rsplit('.',1);setattr(net.get_submodule(parent),part,Project(n))
        out=net(input_ids=torch.from_numpy(ids).cuda(),use_cache=False)
        require(out.past_key_values is None and out.logits.shape==(96,64,32000)
                and out.logits.dtype==torch.float32 and state.names==order and len(set(order))==224
                and set(layers)==set(range(32)),'incomplete forward')
        worst=0.;matches=0
        for i in range(96):
            y=out.logits[i].cpu().numpy();require(np.isfinite(y).all(),'invalid logits')
            if i<32:continue
            ref=reference[i-32];worst=max(worst,float(np.abs(y-ref).max()))
            matches+=int((y.argmax(-1)==ref.argmax(-1)).sum())
    require(worst<=.002 and matches>=.999*4096,'held-out W8 route reference diverged')
    save(a.out/'receipt.json',dict(method='diagonal-v1',calibration=CAL_SHA,panel=PANEL,proof=PROOF,
         summary=SUMMARY,ref=summary['files']['down'],model=PACKAGE,demand=DEMAND_TABLE,lib=PINS['generic'],
         device=device,torch=str(torch.__version__),cuda=torch.version.cuda,reference=dict(max_abs=worst,
         top1_matches=matches,positions=4096),price=bill,layers=layers,witness=WITNESS))
    print('captured and verified',matches,worst,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('cal','hold','matched','out'):p.add_argument(arg,type=Path)
    run(p.parse_args())
