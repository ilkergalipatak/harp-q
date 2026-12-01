"""Dense causal reference, same 24 clock inputs; NOT a token-latency measurement."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from anchor_device import attach_shared
from harpq import mixtral_wsl as wsl
from harpq.mistral_packing import native_checksum
from qcompact_oracle import GPU,MANIFEST,MAP,PROBE,save,setup,tokens,write
from qlayer_model import BandEngine


def own_control(a,e,net,state,order,idle,idx):
    """Independent causal forward from scratch at every emission (no shared physical KV)."""
    import sys,time
    from harpq.anchor_wire import decode_request
    if a.wiki.exists() or a.play.exists():raise ValueError("panel visible to oracle")
    horizon,ids,_=decode_request(sys.stdin.read(2048),"own");emitted=[]
    calls=[];bills=[];captures={};live_scores=[];live_choices=[]
    if getattr(a,'mc1_down',False) and horizon!=4:raise ValueError('four emissions required')
    print("READY",time.monotonic_ns(),flush=True)
    for j in range(horizon):
        state.names.clear();e.capture.clear();before=e.read
        if getattr(a,'mc1_down',False):e.down_seen={}
        if getattr(a,'mc1_rank_witness',False):
            from micro_selector_capture import Capture
            if not a.mc1_down:raise ValueError('MC1 down-only witness')
            e.witness=Capture('mc1-wiki',len(ids))
        probe=getattr(a,'mc1_quarter_probe',False) and j==0
        if probe:
            from micro_selector_capture import Capture
            if not a.mc1_down or not a.mc1_live_rows or a.mc1_selector:raise ValueError('dynamic MC1 issued prefill only')
            e.witness=Capture('quarter-play64',len(ids))
        y=net(input_ids=torch.tensor([ids],device="cuda"),use_cache=False)
        if (state.names!=order or len(order)!=224 or len(e.capture)!=32 or e.gate is not None
                or e.read-before!=sum(sum(idx[n]["size"][:e.depths[n]]) for n in order)):
            raise ValueError("incomplete independent dense forward")
        pred=int(y.logits[0,-1].argmax());emitted.append(pred)
        if getattr(a,'mc1_down',False):
            calls.extend([int(n.split('.')[2]),d] for n,d in e.down_seen.items())
            bills.append([len(ids),e.read-before])
        if getattr(a,'mc1_live_rows',False):
            from harpq.down_generation import issued_rows
            if not a.mc1_down:raise ValueError('MC1 full-history diagnostic only')
            sl=issued_rows(j,len(ids))
            live_scores.extend(y.logits[0,sl].cpu().numpy().copy())
            live_choices.extend(np.stack([e.capture[i][0,sl] for i in range(32)],axis=1))
        if getattr(a,'mc1_rank_witness',False):
            from harpq.qlayer import micro_pages
            for t,i in e.witness.sites:
                if not np.array_equal(micro_pages(e.witness.rows[f't{t}l{i}']['bands']),e.capture[i][0,t]):
                    raise ValueError('capture did not describe the observed full-history ranks')
            dest=a.out/f'width-{len(ids)}';dest.mkdir();captures[str(len(ids))]=e.witness.save(dest)
        if probe:
            quarter_capture=e.witness.save(a.out);e.witness=None
        print("TOKEN",j,ids[-1],pred,time.monotonic_ns(),flush=True)
        if pred==2 or j+1==horizon:break
        ids.append(pred)
    scores=y.logits[0].cpu().numpy()
    if list(scores[15:].argmax(-1))!=emitted:raise ValueError("dense causal prefix changed its own continuation")
    choices=np.stack([e.capture[i][0] for i in range(32)],axis=1)
    pin=save(a.out,"own",scores,choices)
    extra={}
    if live_scores:extra['issued']=save(a.out,'issued',live_scores,live_choices)
    if captures:extra['selector_widths']=captures
    if getattr(a,'mc1_quarter_probe',False):extra['quarter_capture']=quarter_capture
    if getattr(a,'mc1_down',False):
        from harpq.down_generation import PACK,verify_calls
        verify_calls(calls,len(emitted));extra['mc1']=dict(pack=PACK,calls=calls,forwards=bills)
    write(a.out/"result.json",dict(gpu=GPU,idle=idle,manifest=MANIFEST,map=MAP,probe=PROBE,
                                   archive=pin,inputs=ids,emitted=emitted,**extra))


@torch.inference_mode()
def run(a):
    idle,_,idx,maps=setup(a)
    if getattr(a,'mc1_down',False):
        from score_mistral_cells import Cells
        from harpq.down_generation import load_down
        if not a.own_wire or a.rolling_own or a.teacher64:raise ValueError('full-history MC1 only')
        e=Cells(a.packs,idx,native_checksum(a.crc));e.new=load_down(a.packs,idx);e.cellroot=a.packs
    else:e=BandEngine(a.packs,idx,native_checksum(a.crc))
    e.capture={};e.maps=maps;e.depths={};e.sizes=[472]*32
    net,state,order,_,_=attach_shared(a.shared,idx,e);state.prefix="micro"
    if getattr(a,'mc1_selector',None):
        if a.mc1_selector!='fixed-reload' or not a.mc1_down or not a.mc1_live_rows:
            raise ValueError('fixed calibrated full-history oracle only')
        state.prefix='staticmicro'
    if getattr(a,"teacher64",False):
        import sys
        from harpq.micro_teacher import oracle_inputs
        if a.wiki.exists() or a.play.exists() or a.own_wire:raise ValueError("invalid teacher oracle")
        ids=oracle_inputs(sys.stdin.read(2048),a.prefix_only)
        if getattr(a,'selector_panel',None):
            from micro_selector_capture import Capture
            e.witness=Capture(a.selector_panel,len(ids))
        y=net(input_ids=torch.tensor([ids],device="cuda"),use_cache=False)
        if (state.names!=order or len(order)!=224 or e.gate is not None or len(e.capture)!=32
                or y.logits.shape!=(1,len(ids),32000) or y.past_key_values is not None
                or e.read!=sum(sum(idx[n]["size"][:e.depths[n]]) for n in order)):
            raise ValueError("incomplete matched-history oracle")
        c=np.stack([e.capture[i][0] for i in range(32)],axis=1)
        pin=save(a.out,"teacher",y.logits[0].cpu().numpy(),c)
        result=dict(idle=idle,gpu=GPU,manifest=MANIFEST,map=MAP,probe=PROBE,inputs=ids,archive=pin)
        if getattr(e,'witness',None):result['selector']=e.witness.save(a.out)
        return write(a.out/"result.json",result)
    if getattr(a,"rolling_own",False):
        from micro_rolling_oracle import rolling
        return rolling(a,e,net,state,order,idle,idx)
    if getattr(a,"own_wire",False):return own_control(a,e,net,state,order,idle,idx)
    ids=np.stack([tokens(a,k) for k in ("wiki","play")])
    y=net(input_ids=torch.from_numpy(ids).cuda(),use_cache=False)
    if (state.names!=order or len(order)!=224 or len(e.capture)!=32 or e.gate is not None or
        e.read!=sum(sum(idx[n]["size"][:e.depths[n]]) for n in order) or y.logits.shape!=(2,12,32000)):
        raise ValueError("dense causal oracle")
    z=y.logits.cpu().numpy();choices=np.stack([e.capture[i] for i in range(32)],axis=2)
    archives={k:save(a.out,k,z[t],choices[t]) for t,k in enumerate(("wiki","play"))}
    write(a.out/"result.json",dict(archives=archives,gpu=GPU,idle=idle,manifest=MANIFEST,map=MAP,probe=PROBE))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packs","shared","maps","fit","crc","wiki","play","out"):p.add_argument(k,type=Path)
    p.add_argument("--own-wire",action="store_true")
    p.add_argument("--rolling-own",action="store_true")
    p.add_argument("--mc1-down",action="store_true")
    p.add_argument("--mc1-selector",choices=('fixed-reload',))
    p.add_argument("--mc1-quarter-probe",action='store_true')
    p.add_argument("--mc1-rank-witness",action='store_true')
    p.add_argument("--mc1-live-rows",action='store_true')
    p.add_argument("--free-rank-witness",action="store_true")
    p.add_argument("--teacher64",action="store_true")
    p.add_argument("--prefix-only",action="store_true")
    p.add_argument("--selector-panel",choices=('wiki','play'))
    with wsl.gpu_lock(GPU):run(p.parse_args())
