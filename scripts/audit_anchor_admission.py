"""Independent, CPU-only audit of the 12 WSL development cases, not a timing verdict."""
import argparse
import json
from io import BytesIO
from pathlib import Path
from statistics import median

import numpy as np

from anchor_private_weights import inventory, q4_inventory
from audit_anchor_fence_long import LONG
from audit_anchor_wire import CAL, FUSED, GPU, MANIFEST, QUALITY, SHARED, read_score_rows
from harpq.anchor_mps import check_exchange
from harpq.anchor_phase_io import dense_read_floor, phase_io, grade_scope
from harpq.anchor_private import check_cold_pages
from harpq.anchor_wire import encode_request, score_events
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission

SHORT = '71f56537a54e82bb918616f15954f11ae79cdef353d5be71c1e0bde788061804'
LIB = '10c02960cc872015aae7e037f7f02fcd596fefeb8f5ca0330984557881a4464f'
Q4_BIN = '6942a3ffbb312490d4adcd2db97a270749fb064c51a3656416e8ec03375e0c26'
SEAL = '945214cba663c4eb16ea9e98711de7cc7300e56a3a6fe9e5c4c0c8080c2f700d'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(a):
    weights = json.loads(bound_bytes(a.root/'weights/seal.json', SEAL, 1<<20))
    expected = dict(harp=inventory(a.packs, a.shared, a.quality, a.table), q4=q4_inventory())
    cal = np.load(BytesIO(bound_bytes(a.cal, CAL, 65536)), allow_pickle=False)[0].tolist()
    table = sha256_file(a.table)
    seen_groups, seen_pids, cases = set(), set(), {}
    for prefix, horizon in [('', 4), ('phase-', 4), ('long-', 32)]:
        archive = a.archive if horizon == 4 else a.archive/'long'
        old = (('audit.json', SHORT) if horizon == 4 else ('audit-verified.json', LONG))
        refs = json.loads(bound_bytes(archive/old[0], old[1], 1<<20))['arms']
        for arm in ('harp', 'q4'):
            for gib in (2, 4):
                key = f'{prefix}{arm}-{gib}'
                path = a.root/'out'/key
                raw = json.loads((path/'raw.json').read_bytes())
                req = encode_request(cal,horizon,'common')
                require((raw['rc'],raw['arm'],raw['mode'],raw['gpu'],raw['panel'],raw['request'],
                         raw['gib'],raw.get('horizon',4)) == (0,arm,'identity',GPU,CAL,req,gib,horizon)
                        and 'error' not in raw and 'microsoft' in raw['kernel'].lower(), key+' request')
                require(raw['client_cap_mib'] is None and raw['comparison_eligible'] is False
                        and raw['client_lib']==LIB and sha256_file(path/'stderr')==raw['stderr'], key+' identity')
                verify_admission(GPU,raw['pre'])
                check_exchange('identity',raw['hello'],raw['reply'],raw['pid'],raw['peer'],GPU)
                group=raw['cgroup'];pid=raw['pid']
                events={k:int(v) for k,v in (line.split() for line in raw['memory_events'].splitlines())}
                require(group.startswith('run-') and group not in seen_groups and pid not in seen_pids
                        and raw['limit']==gib<<30 and raw['swap']==0
                        and events['oom']==events['oom_kill']==0, key+' scope')
                seen_groups.add(group);seen_pids.add(pid)
                cold=raw['cold']
                require(cold['seal']==SEAL and cold['arm']==arm,key+' fixture')
                check_cold_pages(expected[arm],weights[arm],cold)
                ref=refs[f'{arm}-common-{2 if horizon==32 else gib}']
                mat=read_score_rows(archive/'oracle'/f'{arm}-common.npy',ref['oracle'],horizon)
                scores=score_events(raw['launch'],raw['events'],req,'common')
                require(scores==raw['scores'] and len(scores['tokens'])==horizon and
                        scores['stop']==ref['stop']=='horizon' and scores['last_inputs']==ref['inputs'] and
                        scores['tokens']==mat.argmax(1).tolist()==ref['tokens'],key+' independent predictions')
                warm=4508975104 if gib==2 else 2433875968
                out=dict(raw=sha256_file(path/'raw.json'), oracle=ref['oracle'], tokens=horizon,
                         cold_pages=cold['pages'],cold_files=cold['files'],peak=raw['peak'],max_events=events['max'],
                         scope_grade=grade_scope(raw['limit'],raw['peak'],events))
                cmd=raw['command']
                if arm=='harp':
                    m=json.loads((path/'model.json').read_bytes())
                    require((m['quality'],m['table'],m['manifest'],m['shared_manifest'],m['fused'])==
                            (QUALITY,table,MANIFEST,SHARED,FUSED) and
                            (m['shared'],m['shared_device'],m['kv_bytes'],m['auth_workers'],m['fenced_upload'])
                            ==(524820480,1049640960,(15+horizon)*262144,4,True) and
                            m['bills']==[[5475663872,5343543296]]+[[warm,4807000064]]*(horizon-1)
                            and [s.rsplit('/weights/',1)[-1] for s in cmd[3:7]]==
                            ['harp/shared','harp/packs','harp/quality.json','harp/chosen.bin'],key+' HARP')
                    out['model']=sha256_file(path/'model.json')
                    ram=(384 if gib==2 else 2304)<<20; gpu=512<<20
                    allocated=m['packet_allocations']
                    require(len(allocated)==5 and 0<allocated[3]<=ram and 0<allocated[4]<=gpu,key+' pools')
                    out['fixed_pool_bound']=dense_read_floor(m['bills'][0][1],gpu,ram,warm)
                else:
                    require(raw['executable']==Q4_BIN and 'offloaded 14/33 layers to GPU' in (path/'stderr').read_text()
                            and cmd[1].endswith('/weights/q4/model.gguf') and
                            cmd[2:]==['14','16','0','--wire-common'],key+' GGUF')
                if prefix:
                    require(raw['live_scope'].endswith('/'+group) and
                            (raw['live_exe']==cmd[0] if arm=='q4' else Path(raw['live_exe']).name=='python3.12'),
                            key+' live executable/scope')
                    phases=raw['phases']
                    for i,(_,arrival) in enumerate(raw['events']):
                        end=(raw['events'][i+1][1] if i+1<len(raw['events']) else phases[-1]['at'])
                        require(arrival<=phases[2+i]['at']<end,key+' sample/event order')
                    ph=phase_io(phases,horizon,1<<20)
                    w=ph['warm_bytes'];ph.update(median=median(w),total=sum(w),maximum=max(w))
                    if arm=='harp':ph['bill_mismatches']=[i for i,v in enumerate(w,1) if v!=warm]
                    out['io']=ph
                cases[key]=out
    return dict(cases=cases,seal=SEAL,refs=[SHORT,LONG],comparison_eligible=False,
                all_no_pressure=all(c['max_events']==0 for c in cases.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','archive','packs','shared','quality','table','cal'):
        p.add_argument(n,type=Path)
    print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
