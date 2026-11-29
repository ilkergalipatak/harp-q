"""Replay the real parent clocks and compare the one-pinned-slot worker to sealed FP32 receipts."""
import argparse,json
from pathlib import Path
from io import BytesIO
import numpy as np
from audit_anchor_confirmation import GPU,MANIFEST
from audit_anchor_decode import QUALITY
from audit_anchor_wire import CAL,FUSED
from harpq.anchor_fence_grade import design,decision
from harpq.anchor_residency import choose_slots,sizes,expected_step
from harpq.anchor_shared import SHARED
from harpq.anchor_wire import encode_request,score_events
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission


PRIOR='6ff2d16de212b78ad330cc0c8a298da412c5dc3da60407538374c558b45438c7'


def audit(root,prior,manifest,table,cal):
    def check(ok,msg):
        if not ok:raise ValueError(msg)
    def read(path):return json.loads(path.read_bytes())
    old=json.loads(bound_bytes(prior,PRIOR,65536));sha=old['placement']
    idx=json.loads(bound_bytes(manifest,MANIFEST,1<<20))['matrices']
    plan=dict(zip(sorted(idx),bound_bytes(table,sha,224),strict=True))
    panel=np.load(BytesIO(bound_bytes(cal,CAL,65536)),allow_pickle=False)
    scopes=set();evidence={};observations={};rows={};last=0
    repeat=any(root.glob('r1-g*-p*-*'))
    def trial(name,g,row,fence,witness):
        folder=root/name;m=read(folder/'model.json');r=read(folder/'raw.json')
        req=encode_request(panel[row].tolist(),4,'common');verify_admission(GPU,r['idle'])
        check((r['rc'],r['panel'],r['request'],r['mode'],r['row'],r['gpu'])==(0,CAL,req,'common',row,GPU)
              and r['filesystem_cold_verified'] is False and r['client_vram_cap'] is None,'wrong WSL admission')
        unit=r['cgroup'];events=dict(x.split() for x in r['memory_events'].splitlines())
        check(unit.startswith('run-') and unit not in scopes and 0<r['peak']<=r['limit']==g<<30 and
              r['swap']==0 and all(events[k]=='0' for k in ('max','oom','oom_kill')),'bad scope')
        scopes.add(unit)
        cmd=r['command'];check(cmd.count('--auth-workers')==1 and cmd[cmd.index('--auth-workers')+1]=='4'
            and (cmd.count('--fenced-upload')==int(fence)) and (cmd.count('--score-evidence')==int(witness))
            and '--profile-warm' not in cmd,'trial arms')
        v=score_events(r['launch'],r['events'],req,'common')
        check(v==read(folder/'scores.json') and v['stop']=='horizon' and
              sha256_file(folder/'stderr')==r['stderr'],'clock or stderr')
        slots=choose_slots(idx,plan,512<<20,(384 if g==2 else 2304)<<20)
        peak=max(sizes(m,4)[1] for m in idx.values())
        alloc=[max(max(m['size']) for m in idx.values()),peak,peak,
               *(sum(size for tier,_,size in slots.values() if tier==t) for t in ('ram','gpu'))]
        bills=[expected_step(idx,plan,slots,False)]+[expected_step(idx,plan,slots,True)]*3
        check([m[k] for k in ('quality','manifest','shared_manifest','fused','table','kv_bytes')]==
              [QUALITY,MANIFEST,SHARED,FUSED,sha,19*262144] and m['packet_allocations']==alloc and
              m['bills']==bills and m['auth_workers']==4 and m['fenced_upload'] is fence,'runtime identity or traffic')
        check(('score_witness' in m)==witness and ('fence_counts' in m)==witness and
              'instrumented_steps' not in m,'diagnostic active in clocks')
        reference=old['scores'][f'check-g{g}-p{row}-w4']
        if witness:
            steps=m['score_witness'];tokens=[];process_delta=[]
            check(len(steps)==4,'missing step')
            sums=[sum(d for n,d in plan.items() if n not in slots),
                  sum(d*(idx[n]['shape'][0]//128) for n,d in plan.items() if n not in slots),bills[-1][0]]
            for j,(s,digest) in enumerate(zip(steps,reference['hashes'],strict=True)):
                arr=np.load(BytesIO(bound_bytes(folder/'logits'/f'{j}.npy',digest,3<<20)),allow_pickle=False)
                check(arr.shape==(16 if not j else 1,32000) and arr.dtype==np.float32 and s['sha']==digest
                      and np.isfinite(arr).all(),'wrong logits')
                check([s[k] for k in ('frame_calls','frames','frame_bytes')]==(sums if j else [0]*3),'auth coverage')
                tokens.append(int(arr[-1].argmax()));process_delta.append(s['process_reads']-bills[j][0])
            f=m['fence_counts'];copies=len(plan)+3*(len(plan)-sum(t=='gpu' for t,_,_ in slots.values()))
            check(f['uploads']==f['releases']==copies and 0<f['disk_finished']<=f['disk_pending']<=copies,
                  'unreleased copy or no evidence of device progress during staging')
            observations[f'{g}-{row}']=dict(tokens=tokens,hashes=reference['hashes'],events=f,os_extra=process_delta,
                                            allocations=alloc,bills=bills)
        check(v['tokens']==observations[f'{g}-{row}']['tokens'],'wrong token stream')
        evidence[name]=dict(raw=sha256_file(folder/'raw.json'),model=sha256_file(folder/'model.json'),peak=r['peak'])
        if not witness:evidence[name].update(ttft_ns=v['ttft_ns'],decode_ns=v['decode_ns'])
        return r,v
    for g in (2,4):
        for row in (0,1):trial(f'w-g{g}-p{row}',g,row,True,True)
    for key,arms in design():
        rep,g,row=key
        if rep and not repeat:continue
        rows[key]={}
        for arm in arms:
            r,v=trial(f'r{rep}-g{g}-p{row}-{arm}',g,row,arm=='fence',False)
            check(r['launch']>last,'unbalanced or overlapping run order');last=r['events'][-1][1]
            rows[key][arm]=v['decode_ns'],v['ttft_ns']
    actual={p.name for p in root.iterdir() if p.is_dir() and (p.name.startswith('w-g') or
                                                            p.name[:1]=='r' and p.name[1:2].isdigit())}
    check(actual==set(evidence),'unplanned trial directory')
    return dict(prior=PRIOR,quality=QUALITY,timing=decision(rows),witness=observations,runs=evidence,external='not tested')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','manifest','table','cal'):p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.prior,a.manifest,a.table,a.cal),sort_keys=True,allow_nan=False))
