"""Separate 32-step correctness witness, never a timing comparison."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_anchor_fence import PRIOR,GPU,QUALITY,MANIFEST,SHARED,FUSED,CAL
from audit_anchor_wire import read_score_rows
from harpq.anchor_decode_check import check_scores
from harpq.anchor_wire import encode_request,score_events
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission


LONG='6914442b7aa5926c4e0bf5445b834bcf30b4bc3d8b952d58f0b6a5a0888dfd64'


def audit(root,archive,cal,short_sha):
    def read(p):return json.loads(p.read_bytes())
    def check(cond,msg):
        if not cond:raise ValueError(msg)
    prev=json.loads(bound_bytes(archive/'audit-verified.json',LONG,1<<20))
    short=json.loads(bound_bytes(root/'audit.json',short_sha,1<<20))
    check(short['prior']==PRIOR and short['timing']['verdict']=='passed','short admission')
    ids=np.load(BytesIO(bound_bytes(cal,CAL,65536)),allow_pickle=False)[0].tolist();out={};groups=set()
    for g,mode in ((2,'own'),(4,'common')):
        tag='harp-'+mode;folder=root/f'long-{mode}-{g}';m=read(folder/'model.json');r=read(folder/'raw.json')
        ref=prev['arms'][tag+'-2'];matrix=read_score_rows(archive/'oracle'/(tag+'.npy'),ref['oracle'],32)
        base=short['witness'][f'{g}-0'];req=encode_request(ids,32,mode)
        verify_admission(GPU,r['idle']);events=dict(line.split() for line in r['memory_events'].splitlines())
        check((r['gpu'],r['mode'],r['row'],r['rc'],r['panel'],r['request'])==(GPU,mode,0,0,CAL,req) and
              r['client_vram_cap'] is None and r['filesystem_cold_verified'] is False and
              sha256_file(folder/'stderr')==r['stderr'],'wrong worker')
        check(r['cgroup'].startswith('run-') and r['cgroup'] not in groups and r['swap']==0 and
              0<r['peak']<=r['limit']==g<<30 and all(events[k]=='0' for k in ('max','oom','oom_kill')),'envelope')
        groups.add(r['cgroup'])
        v=score_events(r['launch'],r['events'],req,mode)
        check(v==read(folder/'scores.json') and v['stop']==ref['stop']=='horizon' and
              v['tokens']==ref['tokens'] and v['last_inputs']==ref['inputs'] and len(v['tokens'])==32,'trajectory')
        # The sealed short audit binds this native table to the old full-score oracle.
        shortmodel=root/f'w-g{g}-p0/model.json'
        check(sha256_file(shortmodel)==short['runs'][f'w-g{g}-p0']['model'],'short model receipt')
        check([m[k] for k in ('quality','manifest','shared_manifest','fused','table')]==
              [QUALITY,MANIFEST,SHARED,FUSED,read(shortmodel)['table']] and m['packet_allocations']==base['allocations']
              and m['bills']==[base['bills'][0]]+[base['bills'][1]]*31 and
              (m['fenced_upload'],m['auth_workers'],m['kv_bytes'])==(True,4,47*262144),'model or traffic')
        calls=[];rows=[];process=[]
        check(len(m['score_witness'])==32,'missing score rows')
        for j,s in enumerate(m['score_witness']):
            z=np.load(BytesIO(bound_bytes(folder/'logits'/f'{j}.npy',s['sha'],3<<20)),allow_pickle=False)
            check(z.shape==(1 if j else 16,32000) and z.dtype==np.float32 and np.isfinite(z).all(),'invalid scores')
            if not j:check(s['sha']==base['hashes'][0],'different prefill')
            rows.append(z[-1]);process.append(s['process_reads']-m['bills'][j][0])
            calls.append([s[k] for k in ('frame_calls','frames','frame_bytes')])
        expected=([517,25240] if g==2 else [232,10192])+[base['bills'][1][0]]
        f=m['fence_counts'];check(calls==[[0]*3]+[expected]*31 and f['uploads']==f['releases']==224+31*197
                                 and 0<f['disk_finished']<=f['disk_pending']<=f['uploads'],'authentication or DMA')
        out[mode]=dict(gib=g,score=check_scores(np.stack(rows),matrix),peak=r['peak'],kv=m['kv_bytes'],
                       events=f,process_extra=process,raw=sha256_file(folder/'raw.json'),
                       model=sha256_file(folder/'model.json'),reference=ref['oracle'])
    return dict(short=short_sha,archive=LONG,cases=out,performance='not measured')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','archive','cal'):p.add_argument(k,type=Path)
    p.add_argument('short_sha');a=p.parse_args()
    print(json.dumps(audit(a.root,a.archive,a.cal,a.short_sha),sort_keys=True,allow_nan=False))
