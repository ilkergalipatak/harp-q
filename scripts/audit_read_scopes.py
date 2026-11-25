"""Read-only replay of three completed and previously pinned Mistral experiments."""
import argparse
import json
from pathlib import Path
from audit_dense_links import ENVELOPE,bound_json
from harpq.cross_engine import MEASURED
from harpq.demand_witness import scoped_reads,weight_traffic
from harpq.history_lookup import confirmation_cases
from harpq.link_floor import cold_sweeps
from harpq.repaired_envelope import PACKAGE,auth32_cases,auth32_name

CONFIRMED='af36a82440314e86230330e915bd5096c6655bd5159404097dc2d715c645bfdd'


def audit(a):
    env=bound_json(a.upper/'envelope.json',ENVELOPE)
    oracle=bound_json(a.upper/'greedy/report.json',env['oracle'])
    paired=bound_json(a.paired/'measured.json',MEASURED)['rows']
    confirmed=bound_json(a.confirmed/'measured.json',CONFIRMED)['runs']
    names=[auth32_name(*v) for v in auth32_cases()]
    ver=[f'verify32-r{i}-{k}-{rep}' for i,k,rep in confirmation_cases()]
    if set(names)!=set(paired) or set(ver)!=set(confirmed):raise ValueError('incomplete 32-token evidence')
    rows={}
    def visit(root,name,group,n,row,worker):
        u=bound_json(root/name/'native.json',worker);s=bound_json(root/name/'scope.json',row['scope'])
        if (u['receipt']!=PACKAGE or u['events']!=[list(map(int,x.split())) for x in (root/name/'stdout').read_text().splitlines()]
                or s['ids']!=u['ids'] or s['rc']!=0 or s['cold_resident_pages']!=0 or s['events']['oom']!=0
                or len(u['events'])!=n or len(u['io'])!=n+1 or [e[1] for e in u['events']]!=row['tokens']
                or any(v['fallback_projections'] for v in u['read_steps'])):
            raise ValueError('not the original cold, successful, nominal run')
        if 'traffic' in row and weight_traffic(u['steps'])!=row['traffic']:raise ValueError('weight ledger differs')
        opening='fast' if group=='paired32-fast' else None if n==4 else 'demand'
        if u.get('opening')!=opening or s.get('opening')!=opening:raise ValueError('different package opening policy')
        emitted=[len(z['emitted']) for z in u['verification']] if 'verification' in u else [1]*(n-1)
        samples=[]
        for m in range(1,n+1):
            j=cold_sweeps(emitted,n,m)
            samples.append(scoped_reads(u['steps'][:j],u['block_reads'][:j],u['io'][:m+1]))
        if j!=len(u['steps']):raise ValueError('incorrect final pass count')
        last_bad=max((i for i,v in enumerate(samples,1) if not v['process_le_1p2']),default=0)
        rows[name]=dict(group=group,tokens=n,native=worker,scope=row['scope'],at_four=samples[3],
                        process_pass_from=last_bad+1 if last_bad<n else None,**samples[-1])
    for h in (2,4):
        for rep in ('A','B'):
            name=f'harp{h}{rep}';row,=[r for r in env['rows'] if r['name']==name]
            visit(a.envelope_root,name,f'four-eager-{h}GiB',4,row,oracle['reports'][str(h)][rep]['source'])
    for name in names:
        k=name.split('-')[2]
        visit(a.demand_root,name,'paired32-'+k,32,paired[name],paired[name]['native'])
    for name in ver:
        visit(a.demand_root,name,'confirm32-'+name.split('-')[2],32,confirmed[name],confirmed[name]['native'])
    groups={}
    for label in sorted({v['group'] for v in rows.values()}):
        g=[v for v in rows.values() if v['group']==label]
        def span(k):return [min(v[k] for v in g),max(v[k] for v in g)]
        groups[label]=dict(count=len(g),packet=span('packet_ratio'),process=span('process_ratio'),setup=span('setup'),
            at_four_process=[min(v['at_four']['process_ratio'] for v in g),max(v['at_four']['process_ratio'] for v in g)],
            process_pass_from=sorted({v['process_pass_from'] for v in g},key=lambda x:x or 0),
            packet_pass=sum(v['packet_le_1p2'] for v in g),process_pass=sum(v['process_le_1p2'] for v in g))
    return dict(envelope=ENVELOPE,paired=MEASURED,confirmed=CONFIRMED,package=PACKAGE,groups=groups,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('upper','paired','confirmed','envelope-root','demand-root','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();result=audit(a)
    with a.out.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
