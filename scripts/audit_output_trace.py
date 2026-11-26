"""Audit two file-filtered Linux straces alongside the external one-token CLI events."""
import argparse
import json
from pathlib import Path
import re

from budget_scope import save
from embedding_row_pilot import require
from harpq.direct_head import MISTRAL_HEAD_PROBE
from harpq.integrity import sha256_file
from harpq.repaired_envelope import DEMAND_TABLE

E='model.embed_tokens.weight.safetensors'
H='head.safetensors'
QUOTES=[2160148480,4058071040,5955993600,7853916160]
ROW_OFFSETS=(16384,5718016,6799360,118161408)


def check_trace(raw,accepted):
    events=[]
    for line in raw.splitlines():
        opened=re.fullmatch(r'\d+ openat\(.*?, "([^"]+)", O_RDONLY\|O_DIRECT\|O_CLOEXEC\) = \d+<([^>]+)>',line)
        if opened and opened[1]==opened[2]:
            events.append(('open',Path(opened[1]).name));continue
        read=re.fullmatch(r'\d+ preadv2\(\d+<([^>]+)>, \[\{iov_base=.*?, iov_len=(\d+)\}\], 1, (\d+), 0\) = (\d+)',line)
        if read and read[2]==read[4]:
            events.append(('read',Path(read[1]).name,int(read[2]),int(read[3])));continue
        raise ValueError('unexpected file operation or short read')
    want=[('open',E),('open',H),('read',H,4096,0)]
    if accepted:
        want.extend(('read',E,20480,i) for i in ROW_OFFSETS)
        want.extend(('read',H,1<<20,4096+i*(1<<20)) for i in range(250))
    require(events==want,'direct file access outside the expected schedule')


def audit(d):
    for name in ('exact','reject'):check_trace((d/(name+'.trace')).read_text(),name=='exact')
    cap=QUOTES[1]
    require(not (d/'reject.out').read_bytes() and (d/'reject.err').read_text().rstrip().endswith(
        f'ValueError: no eligible complete prefix fits {cap-1} aligned weight bytes; quotes={QUOTES}'),
        'rejection was not a pre-forward budget refusal')
    token,done=[json.loads(line) for line in (d/'exact.out').read_text().splitlines()]
    r=done['result'];s,=r['read_steps'];head=250<<20
    require(token==dict(event='token',request=0,position=1,id=272) and done['event']=='done' and done['request']==0
            and r['token_ids']==[272] and r['eligible_prefixes']==[2] and r['trusted_demand_sha256']==DEMAND_TABLE
            and r['output_head']['probe_sha256']==MISTRAL_HEAD_PROBE and r['output_head']['h2d_bytes']==head
            and r['aligned_read_budget_bytes']==s['combined_charged']==cap and s['combined_quotes']==QUOTES
            and s['charged']==s['completed']==r['traffic']['prompt']['ssd_physical']==3795845120
            and s['row_io']==dict(quoted=81920,charged=81920,returned=81920) and not s['fallback_projections']
            and s['head_io']==dict(quoted=head,charged=head,returned=head,verified_slabs=250),'wrong exact-boundary result')
    return dict(cost=cap,token=272,rejected_token_count=0,opening_head_bytes=4096,accepted_head_slabs=250,
                accepted_input_reads=4,accepted_packet_bytes=s['charged'],
                files={name:sha256_file(d/name) for name in ('reject.out','reject.err','reject.trace','exact.out','exact.trace')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args()
    save(a.directory/'audit.json',audit(a.directory))
