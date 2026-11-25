"""Attribute real authenticated READV wall intervals, bound to the prior release runs."""
import argparse
from pathlib import Path
import re
from statistics import median

from audit_compact_budget import bound, read, require
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.mistral_spec import PROJECTIONS
from harpq.model_phases import auth_clock_step
from run_mistral_pilot import save

PRIOR='3c4636a2fd1b6b1da81059beae6240f0c09bbab678c5e46c1ce3d46e6d8162a8'
PLAN=('ids','receipt','opening','occupied','steps','read_steps','source_mode','source_opens',
      'extent_groups','logits','kv_bytes','probe','pack_hash_backend')
ENVELOPE=('ids','opening','arm','host_gib','ram_layout','limit','swap','rc','cold_resident_pages',
          'file_pages','fixture_control','sources','cache_mib','gpu_mib','aligned_read_budget_bytes','repaired_study')


def audit(root,prior,library):
    release=read(bound(prior,PRIOR))
    refs={r['name']:r for r in release['rows']}
    digest=sha256_file(library)
    require(digest!=release['library'],'expected diagnostic build')
    order=[f'model.layers.{i}.{p}' for i in range(32) for p in PROJECTIONS]
    arms={};seen=set();last=0
    for gib in (2,4):
        for mode,rep in [('fast','A'),('demand','A'),('demand','B'),('fast','B')]:
            tag=f'{mode}{gib}{rep}';d=root/('authclock-'+tag);r=root/tag
            baseline=refs[tag];ref=read(bound(r/'native.json',baseline['native']))
            scope=read(bound(r/'scope.json',baseline['scope']))
            u=read(d/'native.json');s=read(d/'scope.json');ph=read(d/'phases.json')
            require(all(s[k]==scope[k] for k in ENVELOPE) and s['phases'] is True
                    and 0<s['peak']<=s['limit'] and s['events']['oom']==s['events']['oom_kill']==0
                    and s['launch']>last and s['cgroup'] not in seen and s['cgroup'].endswith('.service'),
                    'unmatched diagnostic envelope')
            seen.add(s['cgroup']);bound(d/'stderr',s['stderr'])
            clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
            e=[list(map(int,line.split())) for line in bound(d/'stdout',s['stdout']).read_text().splitlines()]
            t=measured_intervals(e,u['io'],u['probe'],s['launch']);last=e[-1][-1]
            require(len(clients)==1 and u['events']==e and t['tokens']==baseline['tokens'] and
                    all(u[k]==ref[k] for k in PLAN) and u['logits']==baseline['logits'] and
                    (u['library'],ph['library'],ph['schema'],ph['clock'])==(digest,digest,2,'steady-host-ns'),
                    'changed verifier, token, KV, logits or traffic plan')
            bound(d/'logits.npy',baseline['logits'])
            groups=u['extent_groups']
            delta=[b-a for a,b in zip([0]+groups[:-1],groups,strict=True)]
            series=[]
            for i,(rows,n,ledger,step) in enumerate(zip(ph['steps'],delta,u['steps'],u['read_steps'],strict=True)):
                wall=sum(x['native_ns'] for x in rows) if i<2 else t['decode_ns'][i-2]
                series.append(auth_clock_step(rows,order,ledger,step['prefix'],n,wall))
            require(len(series)==5 and sum(sum(x['parts_ns'].values()) for x in series[:2])<=t['prefill_ns'],
                    'invalid prompt clock envelope')
            warm=series[2:]
            arms[tag]=dict(series=series,times=t,logits=u['logits'],phases=sha256_file(d/'phases.json'),
                           native=sha256_file(d/'native.json'),scope=sha256_file(d/'scope.json'),
                           release_decode_ns=baseline['decode_ns'],
                           group_auth_mean_ns=sum(x['parts_ns']['crc_account'] for x in warm)/sum(x['groups'] for x in warm))
    pairs={}
    for gib in (2,4):
        for rep in ('A','B'):
            f,d=(arms[f'{mode}{gib}{rep}'] for mode in ('fast','demand'))
            require([r['groups'] for r in f['series']]==[r['groups'] for r in d['series']],'group schedule changed')
            def diff(bucket):
                return [y['parts_ns'][bucket]-x['parts_ns'][bucket] for x,y in zip(f['series'][2:],d['series'][2:],strict=True)]
            pairs[f'{gib}{rep}']=dict(auth_delta_ns=diff('crc_account'),readv_delta_ns=diff('direct_readv'),
                wall_delta_ns=[b-a for a,b in zip(f['times']['decode_ns'],d['times']['decode_ns'],strict=True)],
                release_delta_ns=median(d['release_decode_ns'])-median(f['release_decode_ns']))
    return dict(prior=PRIOR,diagnostic=digest,arms=arms,pairs=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','library','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();save(a.out,audit(a.root,a.prior,a.library))
