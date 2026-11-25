"""Does each actual native READV cover exactly the offline extent from real scalar reads?"""
import argparse
import json
from pathlib import Path
from audit_compact_budget import bound, read, require
from audit_extent_trace import catalog_index, trace
from harpq.extent_runs import checked_projection, spans
from harpq.integrity import sha256_file

SCALAR_TRACE = '4e366b4d8e41ac43218ff481e221fadea526c3ac2713376651696a1cf7fe2b48'


def observed(path):
    with path.open() as f:
        for line in f:
            if line.startswith(('harpq_readv ', 'harpq_extent ')):
                tag,*row=line.split()
                yield tag,tuple(map(int,row))


def run(a, move_first=False):
    old=read(bound(a.scalar_audit,SCALAR_TRACE))
    base=a.budget/'extentTraceA';cur=a.budget/'vecCappedTrace'
    s0=read(bound(base/'scope.json',old['scope']));u0=read(bound(base/'native.json',old['native']))
    s=read(cur/'scope.json');u=read(cur/'native.json')
    require(s['sources']=='extent' and s['cgroup']!=s0['cgroup'] and 0<s['peak']<=s['limit']
            and s['events']['oom']==s['events']['oom_kill']==0,'wrong scope')
    for k in ('ids','rc','limit','swap','gpu_mib','cache_mib','ram_layout','file_pages','cold_resident_pages',
              'kv_shift','aligned_read_budget_bytes','stdout'):
        require(s[k]==s0[k],'scope mismatch: '+k)
    for k in ('probe','ids','occupied','arm','device','receipt','logits'):
        require(u[k]==u0[k],'native mismatch: '+k)
    bound(cur/'stdout',s['stdout']);bound(cur/'logits.npy',old['logits'])
    require(u['lib']==sha256_file(a.library) and u['lib']!=u0['lib'],'not the new trace build')
    weights=a.budget/'fixtures/full/weights'
    idx=catalog_index(weights)
    files={p.pack:(dev,ino) for (dev,ino,_),p in idx.items()}
    single=trace(bound(base/'stderr',old['trace']),idx)
    actual=observed(bound(cur/'stderr',s['stderr']))
    groups=[]
    for step,prior,witness in zip(u['steps'],u0['steps'],old['groups'],strict=True):
        require({k:v for k,v in step.items() if k!='ns'}=={k:v for k,v in prior.items() if k!='ns'},
                'native packet trajectory or block/charged bytes changed')
        n=size=0
        for row in step['records']:
            packets=checked_projection(single,row)
            sizes={(p.pack,p.offset):p.size for p in packets}
            for p in spans(packets,1<<20,4):
                tag='harpq_extent' if p.size==sizes[p.pack,p.offset] else 'harpq_readv'
                value=next(actual,None)
                if move_first and value is not None:
                    op,(dev,ino,offset,length)=value
                    value=(op,(dev,ino,offset+4096,length))
                    move_first=False
                require(value==(tag,(*files[p.pack],p.offset,p.size)),
                        'actual SQE differs from required matrix-stage range')
                n+=1;size+=p.size
        require((n,size)==(witness['reads']['4'],step['charged']) and size==step['block'],'wrong extent totals')
        groups.append([n,size])
    require(next(actual,None) is None and next(single,None) is None,'trailing direct reads')
    return dict(groups=groups,logits=u['logits'],trace=s['stderr'],library=u['lib'],
                scalar=SCALAR_TRACE,scope=sha256_file(cur/'scope.json'),native=sha256_file(cur/'native.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('budget','library','scalar-audit'):p.add_argument('--'+k,type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output',type=Path)
    mode.add_argument('--negative-control',action='store_true',help='move one SQE by 4 KiB without changing any byte counts')
    a=p.parse_args()
    if a.negative_control:
        try:run(a,True)
        except ValueError as err:
            if str(err)!='actual SQE differs from required matrix-stage range':raise
            print('rejected equal-byte wrong-offset trace')
        else:raise RuntimeError('wrong-offset trace passed')
    else:
        r=run(a)
        with a.output.open('x') as f:json.dump(r,f,sort_keys=True,allow_nan=False)
        print(r['groups'])
