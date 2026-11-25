"""Negative controls against isolated expert package copies. Never mutate the source."""
import argparse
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


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('packages','library','work'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();probe(a.packages,a.library,a.work)
