"""Two-sequence conventional Q6_K control; no claim about HARP-quality parity or Q6 H2D."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from audit_compact_budget import bound,read,require
from audit_memory_envelope import IDS_SHA,Q6
from harpq.cohort_evidence import round_timings
from harpq.integrity import sha256_file


def audit(a):
    b=a.root;gguf=bound(b/'mistral-q6_k.gguf',Q6)
    ids=np.load(bound(a.ids,IDS_SHA),allow_pickle=False)[:2,:16].tolist()
    old=read(bound(b/'audit.json','590e423e918c1320fce441753c1455b693f5d5252e2b946b5ad4c6f7bc3b9d41'))
    long=read(bound(a.prior,'22270748692415c6e811c6735bcc03f2be3816b3e12812e0b145d25e8e30d6e6'))
    expected=[old['q64']['tokens'],long['arms']['sustainedQ4']['tokens'][:4]]
    digest=sha256_file(a.control);arms={};last=0;scopes=set()
    for name,w in [('cohortQsingleA',1),('cohortQjointA',2),('cohortQjointB',2),('cohortQsingleB',1)]:
        d=b/name;s=read(d/'scope.json')
        require((s['arm'],s['rc'],s['ids'],s['cohort_width'],s['host_gib'],s['gpu_mib'],s['limit'],
                 s['swap'],s['cache_mib'],s['control_sha256'])==('q6',0,ids,w,4,2560,4<<30,0,None,digest) and
                s['file_pages']==(gguf.stat().st_size+4095)//4096 and
                s['cold_resident_pages']==s['events']['oom']==s['events']['oom_kill']==0 and
                s['launch']>last and s['cgroup'] not in scopes and s['cgroup'].endswith('.service') and
                0<s['peak']<=s['limit'],'wrong GGUF, capped context, cold state or control order')
        scopes.add(s['cgroup'])
        require(len(set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',
                                   (d/'logs/server.log').read_text())))==1,'one MPS client required')
        err=bound(d/'stderr',s['stderr']).read_text()
        require('offloaded 10/33 layers to GPU' in err and
                re.search(r'^llama_context: n_seq_max\s+= 2$',err,re.M) and
                re.search(r'^llama_context: n_ctx_per_seq\s+= 128$',err,re.M) and
                re.findall(r'^scope_malloc (\d+) (\d+)$',err,re.M)==
                [('16','0'),('2561','2'),('16','0')],'wrong Q6 placement or cap witness')
        io=list(map(int,re.findall(r'^scope_read_bytes (\d+)$',err,re.M)))
        require(len(io)==1+8//w and io==sorted(io),'bad Q6 block-read ledger')
        events=[list(map(int,row.split())) for row in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        require([e[1] for e in events]==[t for pair in zip(*expected) for t in pair],
                'Q6 generated tokens differ from individually run Q6 controls')
        timing=round_timings(events,s['launch']);last=events[-1][-1]
        arms[name]=dict(**timing,warm_block_bytes=io[-1]-io[2//w],host_peak=s['peak'],scope=sha256_file(d/'scope.json'))
    return dict(arms=arms,control=digest,tokens=expected,gguf=Q6)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','prior','control','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();r=audit(a)
    with a.output.open('x') as f:json.dump(r,f,sort_keys=True,allow_nan=False)
    for name,row in r['arms'].items():print(name,row['warm_outputs_per_second'],row['warm_block_bytes'])
