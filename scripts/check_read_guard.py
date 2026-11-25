"""Linux CUDA fault controls: independently counted direct bytes, partial cache and unavailable residuals."""
import argparse
from pathlib import Path
import tempfile
import torch
from budget_scope import read_bytes,save
from check_native_chunks import fixture,corrupt_chunk
from harpq.chunk_container import ChunkedContainerReader
from harpq.integrity import sha256_file
from harpq.torch_projection import ProjectionSession


def run(lib,work,out):
    slot=262144;result={}
    with tempfile.TemporaryDirectory(dir=work) as tmp,torch.inference_mode():
        root=Path(tmp)/'weights'
        fixture(root,shapes=[('m',(129,257)),('n',(3,129))])
        inputs={k:torch.ones(n,device='cuda') for k,n in [('m',257),('n',129)]}
        sizes={'m':129,'n':3}
        with ChunkedContainerReader(root) as reader:
            records=[r for r in reader.records if r.stage==0]
            base=sum((r.length+4095)//4096*4096 for r in records)
            first=next((r.length+4095)//4096*4096 for r in records
                       if r.metadata['matrix_id']=='m' and r.metadata['chunk_index']==0)
            residual=next(r.pack_name for r in reader.records if r.stage==2)
        for allow in (first-1,2*first-1):
            with ProjectionSession(lib,root,0,0,reuse_stage_source=True) as s:
                s.begin_read_limit(allow);start=read_bytes()
                try:s.project('m',inputs['m'],129,1)
                except RuntimeError as err:assert 'before SSD request' in str(err)
                else:raise AssertionError('over-budget read accepted')
                delta=read_bytes()-start;charged=s.end_read_limit()
                assert delta==charged==(0 if allow<first else first)
                assert s.direct_source_opens()==int(charged>0)
                result['deny_'+str(allow)]=[charged,delta,s.direct_source_opens()]
        for mode in ('zero','fixed','compact'):
            cap=0 if mode=='zero' else slot
            with ProjectionSession(lib,root,cap,cap,selective_base=bool(cap),compact_ram=mode=='compact',
                                   reuse_stage_source=True) as s:
                quotes=s.aligned_read_quotes()
                assert quotes==tuple(base*i for i in (1,2,3,4))
                s.begin_read_limit(base)
                assert s.project('m',inputs['m'],129,1)[1]['ssd_physical']>0
                partial=s.aligned_read_quotes()
                s.project('n',inputs['n'],3,1)
                assert s.end_read_limit()==base
                warm=s.aligned_read_quotes()
                assert warm[0]<=partial[0]<=quotes[0] and (mode=='zero' or partial[0]<quotes[0])
                for p,limit in enumerate(warm,1):
                    s.begin_read_limit(limit);start=read_bytes()
                    measured=sum(s.project(k,inputs[k],sizes[k],p)[1]['ssd_physical'] for k in inputs)
                    assert read_bytes()-start==s.end_read_limit()==measured==limit
                if mode=='compact':assert warm[0]==0
                result[mode]=dict(cold=quotes,partial=partial,warm=warm)
        with ProjectionSession(lib,root,slot,0) as s:
            try:s.aligned_read_quotes()
            except RuntimeError as err:assert 'selective base' in str(err)
            else:raise AssertionError('offered unsafe estimate for dynamic replacement')
        pack=root/residual;held=Path(tmp)/'withheld-pack';pack.rename(held)
        with ProjectionSession(lib,root,0,0) as s:
            assert s.aligned_read_quotes()==(base,2*base)
            s.begin_read_limit(2*base)
            for k in inputs:assert s.project(k,inputs[k],sizes[k],4)[1]['effective']==2
            assert s.end_read_limit()==2*base
        held.rename(pack)
        corrupt_chunk(root,'m',2,2)
        with ProjectionSession(lib,root,0,0) as s:
            s.begin_read_limit(s.aligned_read_quotes()[-1]);start=read_bytes()
            _,counts=s.project('m',inputs['m'],129,4)
            delta=read_bytes()-start;charged=s.end_read_limit()
            assert counts['effective']==2 and counts['discarded']==2 and counts['stop'] and delta==charged==counts['ssd_physical']
            result['corrupt_charged']=charged
    save(out,dict(cases=result,library=sha256_file(lib),device=torch.cuda.get_device_name()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('library','work','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.library,a.work,a.out)
