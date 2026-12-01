"""CPU audit of gate-scale numerical results, including the existing same-panel Q4."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_scale import GATES, check_gate_reads, decision
from harpq.mixtral_wsl import verify_admission
from harpq.physical_cohort import PROMPT_DEV

Q4='a8662694ebeef3cccf62184b7001f2e4743ef1212016f51f61fb3d196a2f280a'
OLD='1cdd430673d9b6311b6ec94261af1d8f35f370b4c3610199b5e148caa7203fc6'


def read(path,pin): return json.loads(bound_bytes(path,pin,1<<20))


def need(ok):
    if not ok: raise ValueError('gate-scale evidence mismatch')


def q4_targets(panel,external):
    from audit_qlayer import check_external
    ids=np.load(BytesIO(bound_bytes(panel,PROMPT_DEV,65536)),allow_pickle=False)
    report=read(external/'result.json',Q4); rows=[]
    check_external(external,report,ids,PROMPT_DEV,True,target_rows=rows)
    return dict(q4=Q4,panel=PROMPT_DEV,rows=rows)


def audit(root,old,external,q4):
    # Bind each downstream reference before using any summary. The raw-file
    # ledger is separately sealed outside this run directory.
    pins={line.split()[1]:line.split()[0] for line in (root/'receipts.sha256').read_text().splitlines()}
    need(set(pins)=={f'{arm}/{n}.json' for arm in ('control','candidate') for n in ('verified','result')}
         | {f'build-out/pack/{n}.json' for n in ('manifest','weights')})
    def take(path):return read(root/path,pins[path])
    c=take('control/result.json');a=take('candidate/result.json')
    vc=take('control/verified.json');va=take('candidate/verified.json')
    base=read(old,OLD)
    need(vc==dict(raw=pins['control/result.json'],archived=OLD,reproduced=True))
    need(all(c[k]==base[k] for k in ('target_losses','batches','windows','phase_hashes','down_depths')))
    m=take('build-out/pack/manifest.json');s=take('build-out/pack/weights.json')
    need(m['weights']==pins['build-out/pack/weights.json'] and set(m['matrices'])==set(s)==GATES)
    need(va['gate_pack']==pins['build-out/pack/manifest.json'] and va['control']==vc['raw']
         and va['archived']==OLD and va['raw']==pins['candidate/result.json'])
    need(va['gate_bytes']==check_gate_reads(m['matrices'],va['gate_reads']))
    for v in (c,a):
        verify_admission(base['gpu'],v['idle'])
        need(all(v[k]==base[k] for k in ('panel','map','pack','original','gpu','down_depths','phase_policy'))
             and v['panel']==PROMPT_DEV and len(v['batches'])==1 and v['batches'][0]['calls']==224
             and v['batches'][0]['dense_file_bytes']==5396496384 and 0<v['peak']<=4<<30)
        sel=v['batches'][0]['selections']
        need(set(sel)==set(map(str,range(32))) and all(row['pages']==4096*472 for row in sel.values()))
    need(c['scope']!=a['scope'] and a['boot']==c['boot'])
    old_sel=c['batches'][0]['selections'];new_sel=a['batches'][0]['selections']
    need(va['changed_selection_matrices']==sum(old_sel[k]['hash']!=new_sel[k]['hash'] for k in old_sel))
    verdict=decision(a['target_losses'],c['target_losses'])
    need(verdict.keys()==va['decision'].keys() and all(
        (abs(v-va['decision'][k])<=1e-13 if type(v) is float else v==va['decision'][k]) for k,v in verdict.items()))
    q=json.loads(q4.read_bytes());qr=read(external/'result.json',Q4)
    need(q['q4']==Q4 and q['panel']==PROMPT_DEV and np.array_equal(np.asarray(q['rows']).mean(1),qr['windows']))
    sse=[np.sum([s[n][k] for n in sorted(GATES)],axis=0) for k in ('original_sse','candidate_sse')]
    need(all((x>0).all() and np.isfinite(x).all() for x in sse) and sse[1][1]<sse[0][1])
    weights=sum(v['weights'] for v in s.values())
    need(weights==32*14336*4096)
    def comparison(v):
        d=decision(v['target_losses'],q['rows'])
        return {k:d[k] for k in ('prompt_nll','all_nll','suffix_nll','suffix_upper95')}
    return dict(decision=verdict,versus_dev_q4={k:comparison(v) for k,v in [('control',c),('candidate',a)]},
                weights=weights,changed_groups=sum(v['changed_groups'] for v in s.values()),
                sse_ratio=(sse[1]/sse[0]).tolist(),gate_bytes=va['gate_bytes'],
                total_bytes=c['batches'][0]['dense_file_bytes'],selection_layers_changed=va['changed_selection_matrices'],
                receipts=sha256_file(root/'receipts.sha256'),q4_target_file=sha256_file(q4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    for phase,args in [('q4',('panel','external')),('audit',('root','old','external','q4'))]:
        cmd=sub.add_parser(phase)
        for n in args:cmd.add_argument(n,type=Path)
    a=p.parse_args()
    out=q4_targets(a.panel,a.external) if a.mode=='q4' else audit(a.root,a.old,a.external,a.q4)
    print(json.dumps(out,sort_keys=True,allow_nan=False))
