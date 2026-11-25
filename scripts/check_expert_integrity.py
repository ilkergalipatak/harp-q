"""Negative controls against isolated expert package copies. Never mutate the source."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from check_lazy_experts import SET_SHA,save
from check_routed_experts import require
from harpq.lazy_experts import LazyExperts
from harpq.routed_experts import fixture_matrix
from harpq.torch_projection import ProjectionSession


def probe(packages,library,work):
    work.mkdir(mode=0o700)
    # All writes are to exclusively created, independent copies below work.
    def copy(label,omit):
        root=work/label;root.mkdir();shutil.copyfile(packages/'expert-set.json',root/'expert-set.json')
        shutil.copytree(packages/'expert-2',root/'expert-2',
                        ignore=lambda _,names:[n for n in names if n in omit])
        return root
    def open_native(path):return ProjectionSession(library,path,0,0,reuse_stage_source=True)
    name=fixture_matrix(2,'w1');x=torch.linspace(-1,1,4096,device='cuda')
    def get(root,p):
        with LazyExperts(root,SET_SHA,torch.cuda.current_device(),open_native) as pool:
            return pool.project(name,x,14336,p)
    with torch.inference_mode():
        expected,c=get(packages,1)
        require(c['effective']==1 and c['stop']==0,'unusable base reference')
        fallback=copy('no-residual',{'refine-1.pack'})
        y,c=get(fallback,4)
        require(c['effective']==1 and c['stop']==1 and torch.equal(y,expected)
                and not c['activation_h2d'] and not c['activation_d2h'],'missing residual fallback')
        result=dict(fallback=dict(prefix=c['effective'],stop=c['stop'],base_exact=True))
        for label,omit in [('missing-base',{'base.pack'}),('bad-sha',set())]:
            root=copy(label,omit)
            if label=='bad-sha':
                # Even an unrequested high precision pack of a selected expert is covered.
                with (root/'expert-2/refine-3.pack').open('r+b') as f:
                    b=f.read(1);f.seek(0);f.write(bytes([b[0]^1]))
            try:get(root,1)
            except RuntimeError as ex:
                error=str(ex)
                require(('sha' in error.lower() if label=='bad-sha' else 'base.pack' in error.lower()
                         or 'open' in error.lower()),f'unexpected {label} failure: {error}')
                result[label]=error
            else: raise ValueError(f'{label} unexpectedly executed')
    save(work/'report.json',result)


def demand_probe(package,library,work,receipt,pin):
    from harpq.checkpoint_block import expert_names
    from harpq.chunk_container import ChunkedContainerReader
    from harpq.lazy_experts import bound_bytes
    from harpq.moe_demand import group_options,probe_view
    r=json.loads(bound_bytes(package/'receipt.json',receipt,65536))
    require(r['kind']=='fixture' and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090',
            'negative controls require the reduced RTX fixture')
    cfg=json.loads(bound_bytes(package/'config.json',r['config_sha256'],65536))
    h,m=cfg['hidden_size'],cfg['intermediate_size'];require((h,m)==(256,512),'not reduced fixture')
    work.mkdir(mode=0o700);name=expert_names(2)[0];sub='experts/expert-2'
    x=torch.linspace(-1,1,h,device='cuda');result={}
    def get(root,p):
        opts=group_options(root,receipt,'demand',pin)
        def open_native(path):return ProjectionSession(library,path,0,0,**opts(path))
        with LazyExperts(root/'experts',r['catalog'],torch.cuda.current_device(),open_native) as pool:
            y,c=pool.project(name,x,m,p)
            require(pool.opens==[0,0,1,0,0,0,0,0] and y.is_cuda and
                    c['activation_h2d']==c['activation_d2h']==0,'wrong device or expert opened')
            return y,c
    with torch.inference_mode():
        w2,c=get(package,1);w6,b=get(package,3)
        require((c['effective'],c['stop'],b['effective'],b['stop'])==(1,0,3,0),'wrong positive control')
        for label,omit in [('no-residual',{'refine-1.pack'}),('no-base',{'base.pack'}),('bad-padding',set())]:
            root=work/label;probe_view(package,root,2,omit)
            if label=='no-base':
                try:get(root,1)
                except RuntimeError as e:
                    require('base.pack' in str(e).lower() or 'open' in str(e).lower(),'unexpected missing-base failure')
                    result[label]=str(e);continue
                raise ValueError('missing base emitted weights')
            if label=='bad-padding':
                with ChunkedContainerReader(package/sub) as reader:
                    rec=next(z for z in reader.records if z.stage==3 and z.metadata['matrix_id']==name
                             and z.metadata['chunk_index']==0)
                require(rec.length%4096!=0,'test needs physical padding outside logical CRC')
                with (root/sub/rec.pack_name).open('r+b') as f:
                    pos=rec.offset+rec.length;f.seek(pos);b=f.read(1);require(len(b)==1,'missing padding')
                    f.seek(pos);f.write(bytes([b[0]^1]))
                lower,c=get(root,1)
                require(torch.equal(lower,w2) and (c['effective'],c['stop'])==(1,0),'unused corruption blocked W2')
            y,c=get(root,4)
            expected=(w2,1,1) if label=='no-residual' else (w6,3,2)
            require(torch.equal(y,expected[0]) and (c['effective'],c['stop'])==expected[1:],
                    'invalid optional stage or fallback differed from clean prefix')
            result[label]=dict(effective=c['effective'],stop=c['stop'],clean_prefix_exact=True)
    save(work/'report.json',dict(result=result,receipt=receipt,demand_set=pin,expert=2,device=torch.cuda.get_device_name()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('packages','library','work'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--block-receipt');p.add_argument('--demand-set')
    a=p.parse_args()
    if a.block_receipt and a.demand_set:demand_probe(a.packages,a.library,a.work,a.block_receipt,a.demand_set)
    elif a.block_receipt or a.demand_set:p.error('demand probe requires both pins')
    else:probe(a.packages,a.library,a.work)
