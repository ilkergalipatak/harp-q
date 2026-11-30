"""Registered request and wave order for the two-mode, one-binary Granite clock."""
PANEL='1e7590c772916eefb9e53e1de551ba29d9053e756e9d4f5eef864c32efcffdec'
PREVIOUS='e693c1e57dd27ad313f7ff8769b5ec06b1997076e5f98d93010f44389eedf34d'


def panel_view(panel,wave,period):
    if wave not in (0,1) or period not in range(4):raise ValueError('unknown wave or period')
    warm=panel['warmups'];scored=panel['prompts']
    if len(warm)!=2 or len(scored)!=16 or any(len(row)!=16 for row in warm+scored):
        raise ValueError('not the 16-prompt clock panel')
    batch=scored[8*wave:8*(wave+1)]
    return warm+(batch[::-1] if period%2 else batch)


def clock_jobs(measure):
    for b in ('tight','wide'):
        for i,arm in enumerate('ABBA' if measure else 'AB'):
            for k in ((1,0) if measure and i%2 else (0,1)):
                yield b,(f'p{i}-{k}' if measure else f'q{arm}-{k}'),arm,k,(i if measure else 0)


def expected_reads(routes,slots):
    """Rebuild projection-major reads and post-step residency from ordered router IDs."""
    import numpy as np
    from .granite_extent import span
    routes=np.asarray(routes);slots=np.asarray(slots)
    if (routes.ndim!=4 or routes.shape[-1]!=8 or routes.dtype.kind not in 'iu'
            or not routes.size or routes.min()<0 or routes.max()>=32
            or slots.shape!=(routes.shape[2],32) or not np.isin(slots,[0,1,2]).all()):
        raise ValueError('invalid routes or placement')
    experts=np.sort(routes,axis=-1)
    if np.any(np.diff(experts.astype('i8'),axis=-1)==0):raise ValueError('repeated expert')
    n,t,layers,_=routes.shape
    hits=np.zeros((n,t,layers,32),bool)
    np.put_along_axis(hits,experts,True,axis=-1)
    seen=np.logical_or.accumulate(hits,axis=1);prev=np.zeros_like(seen);prev[:,1:]=seen[:,:-1]
    prior=np.take_along_axis(prev*slots,experts,axis=-1)
    depth=3+((experts==routes[...,0:1])|(experts==routes[...,1:2])).astype('i8')
    rows=np.empty((n,t,layers,2,8,8),'i8')
    for p,part in enumerate(('input','output')):
        a=rows[:,:,:,p];a[...,0]=np.arange(layers)[:,None];a[...,1]=experts
        a[...,2]=p;a[...,3]=a[...,4]=depth;a[...,7]=prior
        bills=np.array([[span(part,tier,d)[1:3] for d in (3,4)] for tier in range(3)])
        a[...,5:7]=bills[prior.astype('i8'),depth-3]
    unit=sum(span(part,0,3)[2] for part in ('input','output'))
    owned=np.stack([(seen*(slots==tier)).sum(axis=(2,3))*unit for tier in (1,2)],axis=-1)
    return rows,owned


def deployment_costs(workers):
    """Describe non-primary costs of the already audited clock; ranges are across processes."""
    jobs=list(clock_jobs(True))
    if set(workers)!={f'{b}/{t}' for b,t,*_ in jobs}:raise ValueError('incomplete measured clock')
    summary={}
    for budget in ('tight','wide'):
        cell={};bill=None
        for i,a in enumerate('ABBA'):
            rows=[workers[f'{budget}/p{i}-{k}']['decode_reads_file_h2d'] for k in (0,1)]
            current=[sum(col) for col in zip(*rows,strict=True)]
            if len(current)!=3 or (bill is not None and current!=bill):raise ValueError('unequal decode bill')
            bill=current
        cell['decode_reads_file_h2d_per_traversal']=bill
        for a,name in [('A','ordinary'),('B','certified')]:
            rows=[workers[f'{b}/{tag}'] for b,tag,arm,_,_ in jobs if b==budget and arm==a]
            def bounds(values):return [min(values),max(values)]
            ranges={k:bounds([r[k] for r in rows]) for k in
                    ('supervisor_table_ms','gross_process_ms','scored_prefill_mean_ms','engine_peak','host_peak')}
            for key in (('table_ready',) if a=='B' else ())+('probe','first_position','first_prediction'):
                ranges[f'launch_to_{key}_ms']=bounds([r['launch_to_ms'][key] for r in rows])
            cell[name]=ranges
        summary[budget]=cell
    return summary
