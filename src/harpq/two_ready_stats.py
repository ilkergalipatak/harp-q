"""Two prompt orders, descriptive pilot ratios. Parent times in ns, reported seconds."""
import numpy as np
from .two_ready import schedule


def compare_clock(cells):
    jobs=schedule(True);tags=[f'g{g}-p{j}-{p}' for j,(g,p,_) in enumerate(jobs)]
    if set(tags)!=set(cells):raise ValueError('incomplete two-cap clock')
    result={}
    for g in (2,4):
        arms={};order_rates={}
        for policy in ('serial','paired'):
            selected=[(rev,cells[t]) for t,(cap,p,rev) in zip(tags,jobs,strict=True) if (cap,p)==(g,policy)]
            v=[c['timing'] for _,c in selected]
            rates=order_rates[policy]={rev:c['tokens']*1e9/c['timing']['makespan_ns'] for rev,c in selected}
            if len(rates)!=2:raise ValueError('missing lane order')
            def metric(field,reduce):return float(reduce([x for row in v for x in row[field]]))/1e9
            intervals=[x for row in v for lane in row['itl_ns'] for x in lane]
            bills=[c['file_h2d'] for _,c in selected]
            if bills[0]!=bills[1]:raise ValueError('order-dependent aggregate traffic')
            arms[policy]=dict(token_s=sum(c['tokens'] for _,c in selected)*1e9/sum(x['makespan_ns'] for x in v),
                mean_ttft_s=metric('ttft_ns',np.mean),max_ttft_s=metric('ttft_ns',max),
                mean_completion_s=metric('completion_ns',np.mean),mean_itl_s=float(np.mean(intervals))/1e9,
                p95_itl_s=float(np.quantile(intervals,.95))/1e9,file_h2d=bills[0],
                by_service_position={field.removesuffix('_ns')+'_s':[float(np.mean([row[field][j] for row in v]))/1e9 for j in range(2)]
                                     for field in ('ttft_ns','completion_ns')})
        result[str(g)]=dict(arms=arms,throughput_ratio=arms['paired']['token_s']/arms['serial']['token_s'],
              order_ratios=[order_rates['paired'][rev]/order_rates['serial'][rev] for rev in (False,True)])
    return result
