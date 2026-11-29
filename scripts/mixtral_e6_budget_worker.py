"""Sealed donor selection and measured native allocations for the fixed-budget E6 run."""
import gc
import json
import torch

from audit_mixtral_phase import tensor_shapes
from audit_mixtral_vo import checked
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_e6_budget import SLOT, donor, placement, visits
from harpq.torch_projection import ProjectionSession
from mixtral_token29 import GPU, PINS, REPORTS
from prepare_mixtral_block import require

E6_REFERENCE='598a73479edb6bb93d6cc5c4e8eb9222cc2217bf6e79fd8d4728ca8a25f3e414'


def frozen_donor(root):
    totals=[0]*8; per_arm={}
    for arm in ('trace33','trace32'):
        r=json.loads(bound_bytes(root/arm/'report.json',REPORTS[arm],65536))
        require(r['pins']==PINS and r['gpu']==GPU and len(r['data'])==45,'bad calibration archive')
        counts=[0]*8
        for j in range(1,9):  # previous depth panel, not the 24 scored windows (skip warm-up)
            row=r['data'][j*5]
            require((row['case'],row['layer'])==(j,0),'bad calibration layer')
            ids=checked(root/arm/f'{j}-0.npz',row,tensor_shapes(62))['top2']
            counts=[a+b for a,b in zip(counts,visits(ids.tolist()),strict=True)]
        per_arm[arm]=counts
        totals=[a+b for a,b in zip(totals,counts,strict=True)]
    return dict(donor=donor(totals),calibration_visits=per_arm,combined=totals,
                source={arm:REPORTS[arm] for arm in per_arm})


class Budget:
    def __init__(self,source,swap):
        self.slots=placement(source,swap)
        self.groups={}; self.peak=0; self.samples=0

    def start(self):
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        f,t=torch.cuda.mem_get_info(); self.initial=t-f

    def sample(self):
        f,t=torch.cuda.mem_get_info()
        self.peak=max(self.peak,t-f); self.samples+=1

    def factory(self,layer):
        def create(lib,path,opts):
            key=f'att{layer}' if path.name=='attention' else 'e'+path.name.removeprefix('expert-')
            require((path.name=='attention' or layer==0) and key in self.slots and key not in self.groups,
                    'unplanned group open')
            group=self.groups[key]={}
            size=self.slots[key]*SLOT
            class Observed(ProjectionSession):
                def _project(session,*args):
                    y,c=super()._project(*args)
                    require(c['gpu_reserved']==size and c['ram_reserved']==0 and c['gpu_slot']==SLOT,
                            'native reservation mismatch')
                    for field in ('gpu_reserved','gpu_slot','device_workspace'):
                        group[field]=max(group.get(field,0),c[field])
                    return y,c
            return Observed(lib,path,size,0,**opts)
        return create

    def finish(self):
        require(self.groups.keys()==self.slots.keys(),'missing active cache')
        pool=sum(v['gpu_reserved'] for v in self.groups.values())
        require(pool==5120*SLOT and self.samples==24*33,'memory coverage mismatch')
        return dict(groups={k:dict(v) for k,v in self.groups.items()},pool=pool,
                    streaming=sum(v['gpu_slot'] for v in self.groups.values()),
                    workspace=sum(v['device_workspace'] for v in self.groups.values()),
                    torch_peak_allocated=torch.cuda.max_memory_allocated(),
                    torch_peak_reserved=torch.cuda.max_memory_reserved(),
                    cuda_start_used=self.initial,cuda_peak_sampled=self.peak,samples=self.samples)
