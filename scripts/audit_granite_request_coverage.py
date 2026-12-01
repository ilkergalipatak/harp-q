"""How much of the expert bank was ever read, not how much was held simultaneously?"""
import argparse
import json
from pathlib import Path
import numpy as np
from admit_granite_gate8_clock import replay
from audit_marian_bands import read,require
from screen_granite_prompt_slots import PINS
from harpq.granite_coverage import FULL,request
from harpq.integrity import sha256_file


def analyze(regression,confirmation):
    aggregate={b:[] for b in ('tight','wide')};texts=set()
    for panel,d in [('regression',regression),('confirmation',confirmation)]:
        primary,pins=replay(d,PINS[panel],panel=='confirmation')
        require(primary['exact'],'qualification failed')
        prompts=read(d/'oracle/oracle.json',pins['oracle/oracle.json'])['prompts'][2:]
        seen={tuple(v) for v in prompts}
        require(len(seen)==8 and not seen&texts,'duplicate scored prompt');texts.update(seen)
        prior=None
        for b in aggregate:
            w=primary['workers'][b+'/q-serial'];base=d/b/'q-serial'
            r=read(base/'period.json',w['period'])
            require(all(sha256_file(base/name)==r[k] for name,k in [('io.txt','io'),('routes.bin','routes')]),
                    'changed range tape')
            ids=np.fromfile(base/'routes.bin','<i4').reshape(10,64,24,8)
            io=np.loadtxt(base/'io.txt',dtype='i8').reshape(10,64,24,8,2,8)
            x=np.stack([request(q,v) for q,v in zip(ids,io,strict=True)])
            require(x[:,-1,3].sum()==w['reads_file_h2d'][1] and
                    (x[2:,-1,3]-x[2:,15,3]).sum()==w['decode_reads_file_h2d'][1],'physical bill mismatch')
            require(prior is None or np.array_equal(prior,x[:,:,:3]),'budgets changed the union')
            prior=x[:,:,:3];aggregate[b].extend(x[2:])
    out={}
    for budget,entries in aggregate.items():
        arr=np.stack(entries);out[budget]={}
        for n in (1,4,16,32,64):
            row=arr[:,n-1];report={}
            for name,v in zip(('experts','w8_experts','unique_file_bytes','cumulative_file_bytes'),row.T,strict=True):
                report[name]=dict(mean=float(v.mean()),min=int(v.min()),max=int(v.max()))
            report['repeat_factor']=float(row[:,3].sum()/row[:,2].sum())
            out[budget][str(n)]=report
    return dict(qualifications=PINS,distinct_prompts=len(texts),expert_bank_bytes=768*FULL,budgets=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('regression',type=Path);p.add_argument('confirmation',type=Path)
    a=p.parse_args();print(json.dumps(analyze(a.regression,a.confirmation),sort_keys=True,allow_nan=False))
