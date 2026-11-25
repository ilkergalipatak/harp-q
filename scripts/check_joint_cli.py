"""Verify the exact boundary, fail-closed source trace and earlier fixed-prefix controls."""
import argparse
import json
from pathlib import Path

from check_embedding_cli import audit as fixed
from embedding_row_pilot import require,save
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.repaired_envelope import DEMAND_TABLE


COST=[1898004480,3795927040,5693849600,7591772160]


def check_rejection(stdout,err,trace):
    tail=f'ValueError: no eligible complete prefix fits {COST[1]-1} aligned weight bytes; quotes={COST}'
    lines=trace.strip().splitlines()
    require(not stdout and err.rstrip().endswith(tail) and len(lines)==1 and 'openat(' in lines[0] and
            'model.embed_tokens.weight.safetensors' in lines[0] and 'O_DIRECT' in lines[0],'wrong rejection')


def audit(d,control):
    refs=fixed(control);out={}
    for name,p,cap in [('exact',2,COST[1]),('short',1,COST[1]-1)]:
        f=d/(name+'.jsonl');lines=[json.loads(x) for x in f.read_text().splitlines()]
        token=refs[p]['tokens'][0]
        require(len(lines)==2 and lines[0]==dict(event='token',request=0,position=1,id=token)
                and (lines[1]['event'],lines[1]['request'])==('done',0),'different first token or events')
        r=lines[1]['result'];s,=r['read_steps']
        require(r['model']=='mistral-repaired' and r['opening']=='demand' and r['trusted_demand_sha256']==DEMAND_TABLE
                and r['prompt_groups']==[4] and r['cache_mib']==[704,256] and r['direct_source']=='extent'
                and r['aligned_read_budget_bytes']==cap and r['eligible_prefixes']==[1,2] and r['token_ids']==[token]
                and s['prefix']==p and s['combined_quotes']==COST and s['combined_charged']==COST[p-1]
                and s['quotes']==[v-81920 for v in COST] and s['row_io']==dict(quoted=81920,charged=81920,returned=81920)
                and s['charged']==s['completed']==r['traffic']['prompt']['ssd_physical']==COST[p-1]-81920
                and not s['fallback_projections'] and r['embedding_rows']==dict(index_sha256=MISTRAL_INDEX,
                aligned_submitted_bytes=81920,resident_table_bytes=0,payload_bytes=65536,h2d_bytes=65536),
                'invalid boundary, source or transfer')
        out[name]=dict(prefix=p,charged=COST[p-1],token=token,source=sha256_file(f))
    check_rejection(*[(d/f).read_text() for f in ('reject.jsonl','reject.err','reject.trace')])
    return dict(cases=out,rejection=sha256_file(d/'reject.trace'),fixed_control=sha256_file(control/'cli-audit.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('study','control','out'):p.add_argument(k,type=Path)
    a=p.parse_args();save(a.out,audit(a.study,a.control))
