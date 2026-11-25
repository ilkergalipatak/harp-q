"""Post-hoc physics diagnostic. Never changes the blind experiment's timing or quality gates."""
import argparse
import json
from pathlib import Path
from audit_dense_links import bound_json,machine
from harpq.blind_dense import PROMPTS,PROTOCOL,run_name,schedule
from harpq.cross_engine import DRIVER
from harpq.demand_witness import weight_traffic
from harpq.history_lookup import committed_groups
from harpq.link_floor import cold_sweeps,link_budget,panel_floor
from harpq.repaired_envelope import PACKAGE


def audit(a):
    t=bound_json(a.timing,a.sha)
    if (t['protocol'],t['prompts'],t['control'])!=(PROTOCOL,PROMPTS,DRIVER) or (
            set(t['runs'])!={run_name(*v) for v in schedule()}):
        raise ValueError('not the audited 36-run panel')
    full=a.harp/'fixtures/full';r=bound_json(full/'receipt.json',PACKAGE)
    cat=bound_json(full/'weights/manifest.json',r['manifest_sha256'])
    hw=machine(full/'weights',cat['packs']);links=[hw['links'][k]['bytes_per_s'] for k in ('ssd','h2d')]
    results={};budgets={}
    for h in (2,4):
        collected={k:[] for k in ('serial','verify')}
        for i in range(6):
            labels={k:run_name(i,h,k) for k in (*collected,'q4')}
            runs={k:t['runs'][v] for k,v in labels.items()}
            bad=[k for k,v in runs.items() if v.get('failure')]
            if bad:
                results[f'{i}-{h}']=dict(failed=bad)
                for series in collected.values():series.append(None)
                continue
            limit=min(len(v['tokens']) for v in runs.values());q=runs['q4']
            target=q['launch_to_token_ns']+sum(q['decode_ns'][:limit-1])
            qs=bound_json(a.gguf/labels['q4']/'scope.json',q['scope'])
            if qs['rc'] or qs['blind_row']!=i:raise ValueError('wrong Q4 scope')
            row={'horizon':limit,'q4_target_ns':target}
            for k,series in collected.items():
                v=runs[k];d=a.harp/labels[k];s=bound_json(d/'scope.json',v['scope'])
                u=bound_json(d/'native.json',v['native']);count=len(v['tokens'])
                if (u['ids']!=s['ids'] or s['ids']!=qs['ids'] or s['cold_resident_pages'] or
                        s['rc'] or s['blind_row']!=i or s['host_gib']!=h or s.get('history_verify',False)!=(k=='verify') or
                        [e[1] for e in u['events']]!=v['tokens'] or u['receipt']!=PACKAGE or
                        weight_traffic(u['steps'])!=v['traffic']):
                    raise ValueError('wrong cold run, token history or transfers')
                if k=='verify':
                    committed_groups(u['ids'],v['tokens'],u['verification'],32)
                    groups=[len(x['emitted']) for x in u['verification']]
                else:groups=[1]*(count-1)
                if len(u['steps'])!=2+len(groups):raise ValueError('incomplete sweep ledger')
                used=cold_sweeps(groups,count,limit)
                times=link_budget(sum(x['ssd_physical'] for x in u['steps'][:used]),
                                  sum(x['weight_h2d'] for x in u['steps'][:used]),*links,target)
                times.pop('min_tokens_per_sweep')
                actual=v['launch_to_token_ns']+sum(v['decode_ns'][:limit-1])
                if times['floor_ns']>actual:raise ValueError('declared traffic incompatible with observed time')
                row[k]=dict(**times,sweeps=used,harp_ns=actual);series.append(times)
            results[f'{i}-{h}']=row
        budgets[str(h)]={k:panel_floor(v) for k,v in collected.items()}
        expected=t['budgets'][str(h)]['matched_ns']
        if any((v is None)!=(expected is None) or (v and v['target_ns']!=expected['q4']) for v in budgets[str(h)].values()):
            raise ValueError('common-horizon clock differs from panel audit')
    return dict(timing=a.sha,protocol=PROTOCOL,package=PACKAGE,machine=hw,rows=results,budgets=budgets)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('harp','gguf','timing','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--sha',required=True);a=p.parse_args();report=audit(a)
    with a.out.open('x') as f:json.dump(report,f,sort_keys=True,allow_nan=False)
