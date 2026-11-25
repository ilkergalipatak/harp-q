"""Compare non-instrumented serial and parallel demand verification at equal traffic and logits."""
import argparse
from pathlib import Path
import re

from audit_auth_clocks import ENVELOPE,PLAN,PRIOR
from audit_compact_budget import bound,read,require
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.model_phases import worker_saving,auth_peaks_match
from run_mistral_pilot import save


def audit(a):
    def config(build):
        keys=('CMAKE_BUILD_TYPE','CMAKE_CUDA_ARCHITECTURES','HARPQ_ENABLE_CUDA','HARPQ_ENABLE_IO_URING',
              'HARPQ_ENABLE_CACHE_DIAGNOSTICS','HARPQ_SCALE_TABLE','HARPQ_FAST_EAGER_SHA','HARPQ_PARALLEL_EXTENT_AUTH')
        lines=(build/'CMakeCache.txt').read_text().splitlines()
        return tuple(next(line.split('=',1)[1] for line in lines if line.startswith(k+':')) for k in keys)
    libs={}
    for lane,build,opt in [('serial',a.serial,'OFF'),('helper',a.helper,'ON')]:
        require(config(build)==('Release','89','ON','ON','OFF','ON','ON',opt),'wrong release build controls')
        libs[lane]=sha256_file(build/'native/cuda/libharpq_torch_projection.so')
    require(libs['serial']!=libs['helper'],'same library')
    refs={r['name']:r for r in read(bound(a.prior,PRIOR))['rows']}
    rows={};seen=set();last=0
    for gib in (2,4):
        for lane,rep in [('serial','A'),('helper','A'),('helper','B'),('serial','B')]:
            tag=f'{lane}{gib}{rep}';d=a.root/('auth-'+tag)
            control=f'demand{gib}{rep}';base=a.root/control;ref=refs[control]
            orig=read(bound(base/'native.json',ref['native']));scope=read(bound(base/'scope.json',ref['scope']))
            u=read(d/'native.json');s=read(d/'scope.json')
            require(all(s[k]==scope[k] for k in ENVELOPE) and not s.get('phases') and s['auth_workers']==lane
                    and 0<s['peak']<=s['limit'] and s['events']['oom']==s['events']['oom_kill']==0
                    and s['launch']>last and s['cgroup'] not in seen and s['cgroup'].endswith('.service'),
                    'wrong worker envelope')
            seen.add(s['cgroup']);bound(d/'stderr',s['stderr'])
            e=[list(map(int,line.split())) for line in bound(d/'stdout',s['stdout']).read_text().splitlines()]
            t=measured_intervals(e,u['io'],u['probe'],s['launch']);last=e[-1][-1]
            clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
            require(len(clients)==1 and u['events']==e and t['tokens']==ref['tokens'] and
                    all(u[k]==orig[k] for k in PLAN) and auth_peaks_match(orig['native_peaks'],u['native_peaks']) and
                    u['library']==libs[lane] and
                    u['logits']==ref['logits'] and u['native_peaks']['host_slot']==4*262144,
                    'changed execution, token, staging buffer or packet path')
            bound(d/'logits.npy',ref['logits'])
            def diffs(k):
                vs=u[k];return [b-a for a,b in zip([0]+vs[:-1],vs,strict=True)]
            parallel,groups=diffs('parallel_auth_groups'),diffs('extent_groups')
            require(len(parallel)==len(groups)==5 and all(0<=n<=g and (n>0)==(lane=='helper')
                    for n,g in zip(parallel,groups,strict=True)),'wrong helper dispatch')
            rows[tag]=dict(**t,parallel=parallel,groups=groups,logits=u['logits'],peak=s['peak'],
                           scope=sha256_file(d/'scope.json'),native=sha256_file(d/'native.json'))
    gains={f'{g}{r}':worker_saving(rows[f'serial{g}{r}']['decode_ns'],rows[f'helper{g}{r}']['decode_ns'])
           for g in (2,4) for r in ('A','B')}
    return dict(prior=PRIOR,libs=libs,rows=rows,decode_saving_pct=gains,passes_5pct=all(v>=5 for v in gains.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','serial','helper','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();save(a.out,audit(a))
