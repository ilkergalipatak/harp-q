"""Full-model gate for an exact scale table; does not infer a speedup from codec timings."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

from audit_compact_budget import bound,read,require
from audit_stage_source import check_tiny,model_arms
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.stage_source import matched_decode


def sustained_check(a,table,pages):
    """Secondary input, not an extra timing pair. Bind to a separately audited dense replay."""
    study=read(bound(a.sustained_prior,'22270748692415c6e811c6735bcc03f2be3816b3e12812e0b145d25e8e30d6e6'))
    gold=study['arms']['sustainedH4']
    old=a.root/'sustainedH4'
    bound(old/'scope.json',gold['scope_sha'])
    prev=read(bound(old/'native.json','d494332fef8c238a93981e811981d01611a9375d4ddeae22ce9e57a79ca0d58f'))
    d=a.root/'scaleTableLong';s=read(d/'scope.json');u=read(d/'native.json')
    require(s['sustained'] and s['arm']=='harp' and s['ids']==study['prompt_ids'] and
            (s['rc'],s['limit'],s['host_gib'],s['swap'],s['gpu_mib'],s['cache_mib'])==(0,4<<30,4,0,2560,[256,1280]) and
            s['sources']=='stage' and s['ram_layout']=='compact' and s['file_pages']==pages and
            s['cold_resident_pages']==s['events']['oom']==s['events']['oom_kill']==0 and 0<s['peak']<=s['limit'],
            'wrong sustained model, budget or cold state')
    require(s['cgroup'].endswith('.service') and len(set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',
            (d/'logs/server.log').read_text())))==1,'wrong sustained client or scope')
    bound(d/'stderr',s['stderr'])
    events=[list(map(int,line.split())) for line in bound(d/'stdout',s['stdout']).read_text().splitlines()]
    times=measured_intervals(events,u['io'],u['probe'],s['launch'],sustained=True)
    require(u['sustained'] and u['library']==table and u['ids']==s['ids'] and u['events']==events and
            times['tokens']==gold['tokens'] and len(times['tokens'])==32 and
            times['decode_read_bytes']==gold['decode_read_bytes'] and u['logits']==gold['native_sha'],
            'sustained trajectory or physical reads changed')
    bound(d/'logits.npy',gold['native_sha'])
    for key in ('source_mode','receipt','steps','occupied','occupancy','source_opens','kv_bytes','kv_trace'):
        require(u[key]==prev[key],'sustained ledger changed: '+key)
    require(u['kv_bytes']==gold['kv_last'] and u['occupied']==gold['occupied'] and
            all(step['weight_h2d']==gold['weight_h2d'] for step in u['steps'][1:]),'wrong sustained H2D, KV or occupancy')
    return dict(tokens=times['tokens'],median_ns=median(times['decode_ns']),decode_ns=times['decode_ns'],
                prior_median_ns=gold['median_ns'],logits=gold['native_sha'],scope=sha256_file(d/'scope.json'))


def audit(a):
    scalar,table=map(sha256_file,(a.scalar,a.table))
    if scalar==table:
        raise ValueError('expected distinct scalar and table builds')
    cases=[('scaleScalarA','stage',scalar),('scaleTableA','stage',table),
           ('scaleTableB','stage',table),('scaleScalarB','stage',scalar)]
    arms,warm,logits=model_arms(a,cases)
    pages=sum((f.stat().st_size+4095)//4096 for f in (a.root/'fixtures/full').rglob('*') if f.is_file())
    reservations=None
    for name,_,_ in cases:
        raw=read(a.root/name/'native.json')
        scope=read(a.root/name/'scope.json')
        require(scope['file_pages']==pages and scope['events']['oom']==0,'incomplete cold files or OOM')
        observed=(raw['native_peaks'],raw['torch_peak'])
        if reservations is None:reservations=observed
        require(observed==reservations,'native temporary/cache or Torch peak changed')
    pairs=[]
    for i in ('A','B'):
        pair=matched_decode(arms['scaleScalar'+i]['decode_ns'],arms['scaleTable'+i]['decode_ns'])
        pairs.append(dict(scalar_ns=pair['packet_ns'],table_ns=pair['stage_ns'],
                          reduction_fraction=pair['reduction_fraction'],passed=pair['passed']))
    return dict(arms=arms,pairs=pairs,passed=all(p['passed'] for p in pairs),tiny=check_tiny(a,table),
                sustained=sustained_check(a,table,pages),
                logits=logits,warm=warm,native_peaks=reservations[0],torch_peak=reservations[1],
                scalar_sha256=scalar,table_sha256=table)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','ids','prior','scalar','table','tiny','tiny-run','sustained-prior','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    report=audit(a)
    with a.output.open('x') as f:json.dump(report,f,sort_keys=True,allow_nan=False)
    print(report['pairs'],'PASS' if report['passed'] else 'REJECT')
    raise SystemExit(0 if report['passed'] else 1)
