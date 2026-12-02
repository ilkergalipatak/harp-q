"""Compare a codec- and device-pool-conditional lower bound to actual historical control clocks."""
import argparse,json,math
from pathlib import Path
from audit_causal_gain import OLD_A
from audit_ffn_floor import read,scope
from audit_live_funded import check
from harpq.channel_bands import LEAF
from harpq.integrity import sha256_file
from harpq.mistral_spec import names
from harpq.v4_link_floor import BYTES_PER_MS,link_floor,payload


def audit(d,wide,external):
    old=read(d/'correction-screen/result.json',OLD_A);scope(old)
    w=read(wide/'wide-0-4/result.json','5ec6e12d0a6d9266beef790bfbd7ddff656d0b388671eded78da2a488d26a038')
    q=read(external/'primary.json','e37c95dd0dc28c3a103f88b3b652da1eb3873cab74b58e6d001b03f7cf5c908e')
    check(sha256_file(external/'link.csv')=='3c8e981d6787286c0dd3d164004757c6a06449b7aaa3d7d099dcf363edc5da2c' and
          set(old['reference_bytes'])==names(True)[0] and all(v==[20,60,12,0] for n,v in old['routes']['base'].items()
          if n.endswith('mlp.up_proj')),'wrong geometry, link, or budget')
    gpu=w['cache_bytes']['gpu'];ram=w['cache_bytes']['ram'];lim=w['cap'];ctl={};demands={}
    z=payload(12)
    check(w['gib']==4 and gpu+ram==z['parents'] and w['reserved']<=lim and
          all(i['parents']==[0,ram] for i in w['steps'][16:]),'same-size live parent pool not demonstrated')
    for name,dem in [('parents_only',z['parents']),('incumbent',z['parents']+z['optional']),
                     ('funded',z['parents']+payload(11)['optional'])]:
        demands[name]=dict(demand_bytes=dem,bounds={k:link_floor(dem,c) for k,c in
                [('historic_weight_pool',gpu),('all_allocator',lim),('all_project_board_cap',2560<<20)]})
    for row in (0,32):
        cell=q['cells'][f'r{row}-4Q'];ms=cell['clock']['mean_ms'];goal=.9*ms
        check(cell['clock']['count']==46 and ms>0 and cell['board_sampled_peak_mib']<=2560,'invalid Q4 reference')
        fit=math.floor(goal*BYTES_PER_MS);required=max(0,demands['incumbent']['demand_bytes']-fit)
        ctl[str(row)]=dict(mean_ms=ms,goal_ms=goal,max_h2d_bytes=fit,min_resident_or_host_computed_bytes=required,
                           extra_over_pool=max(0,required-gpu),extra_over_entire_allocator=max(0,required-lim))
    return dict(body_bytes=z,framed_optional_incumbent=32*92*LEAF,device_weight_pool=gpu,allocator_cap=lim,
                optimistic_bytes_per_ms=BYTES_PER_MS,layouts=demands,wide_budget_reference=ctl)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('study','wide','external'):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(audit(a.study,a.wide,a.external),indent=2,sort_keys=True,allow_nan=False))
