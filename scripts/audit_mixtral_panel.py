"""Replay the wider first-shard panel without running a model or reading another checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_expert_budget import arrays
from audit_mixtral_traffic import inventory, verify_trace
from audit_pretrained_moe_reads import routed_packet_plan
from check_routed_experts import nominal, require
from harpq.checkpoint_block import ATTN, checkpoint_calls, compare_block, expect_sessions
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_plan import validate_block_source
from harpq.moe_demand import GROUPS, group_options
from harpq.moe_open_trace import audit_reads
from mixtral_panel_inputs import LIB, RECEIPT, TABLE, load_panel

PANEL='75b836b82c1f6554ac40e570c8a03022909a9f926ee5c18ab56349be12ef3170'


def panel_trace(p,routes,layouts,packets):
    if len(routes)!=16:raise ValueError('missing panel contexts')
    for i,rows in enumerate(routes):
        yield ('harpq_panel_case',p,i)
        yield from routed_packet_plan(p,rows,layouts,packets)


def read_arm(folder,mode,p):
    rep=json.loads((folder/'report.json').read_bytes())
    stream=mode=='stream'
    require((rep['mode'],rep['kind'],rep['device'],rep['receipt'],rep['library'],rep['panel_sha'],
             rep['panel_prefix'],rep['opening'],rep['demand_set'],rep.get('protect_current',False),
             rep.get('route_id_control_d2h',0))==
            (mode,'pretrained','NVIDIA GeForce RTX 4090',RECEIPT,LIB,PANEL,p,'demand-stage' if stream else 'stage',
             TABLE if stream else None,stream,256 if stream else 0),'wrong worker or source')
    require(set(rep['data'])=={str(p)} and len(rep['data'][str(p)])==16,'missing or wrong prefix/case')
    out=[]
    for i,row in enumerate(rep['data'][str(p)]):
        require(len(row['steps'])==(2 if stream else 0),'wrong number of forwards')
        out.append((arrays(folder,f'c{i:02d}-p{p}',row['hashes']),row['steps']))
    return out


def audit(a):
    d=a.package.resolve();base=a.root/'results';ids,_=load_panel(a.root/'inputs',PANEL,a.ids)
    receipt=json.loads(bound_bytes(d/'receipt.json',RECEIPT,65536))
    cfg=json.loads(bound_bytes(d/'config.json',receipt['config_sha256'],65536))
    validate_block_source('pretrained',receipt,cfg)
    group_options(d,RECEIPT,'demand-stage',TABLE)
    layouts,packets=inventory(d,receipt)
    sizes={};tables={}
    for g in GROUPS:
        m=json.loads((d/g/'manifest.json').read_bytes())
        sizes[g]={v['name']:v['size'] for v in m['packs']};tables[g]=44+32*m['packet_count']
    original=read_arm(base/'original','original',0)
    summary={}
    for p in a.prefixes:
        native=read_arm(base/f's{p}','stream',p);dense=read_arm(base/f'q{p}','oracle',p)
        paths=[];samples=[];lru=[];opens=dict.fromkeys(GROUPS,0);opens['attention']=1
        max_abs=Counter();source_matches=0;selected=Counter();traffic=Counter();decode_pairs=set()
        for i,((y,steps),(ref,_),(raw,_)) in enumerate(zip(native,dense,original,strict=True)):
            stats=compare_block(y,ref,raw,cfg['hidden_size'],cfg['num_attention_heads'],cfg['num_key_value_heads'])
            for k,v in stats['max_abs_vs_packed'].items():max_abs[k]=max(max_abs[k],v)
            source_matches+=stats['source_ordered_top2_rows']
            rows=ref['top2'].tolist();paths.append(rows);decode_pairs.add(tuple(sorted(rows[-1])))
            selected.update(e for pair in rows for e in pair)
            evidence=[]
            for step,decisions in zip(steps,(rows[:3],rows[3:]),strict=True):
                calls=[dict(name=n,rows=w,**nominal(layouts[n],p)) for n,w in checkpoint_calls(decisions)]
                lru,new=expect_sessions(lru,decisions,True)
                for e in new:opens[GROUPS[e+1]]+=1
                require(step['routes']==decisions and step['calls']==calls and
                        step['opens']==[opens[g] for g in GROUPS[1:]],'wrong expert, cache, transfer or fallback')
                io=dict(packets=sum(c['requests'] for c in calls),direct_bytes=sum(c['ssd_physical'] for c in calls),
                        expert_bytes=sum(c['ssd_physical'] for c in calls if c['name'] not in ATTN),
                        h2d_bytes=sum(c['weight_h2d'] for c in calls))
                traffic.update(io);evidence.append(io)
            samples.append(dict(case=i,ids=ids[i].tolist(),routes=rows,steps=evidence,**stats))
        direct=base/f's{p}.direct';sync=base/f's{p}.sync'
        with direct.open() as f:verify_trace(f,panel_trace(p,paths,layouts,packets))
        with sync.open() as f:buffered=audit_reads(f,root=d,sizes=sizes,opens=opens,tables=tables,mode='demand')
        summary[p]=dict(contexts=16,matched_positions=64,experts=sorted(selected),assignments=dict(selected),
                        distinct_decode_pairs=len(decode_pairs),max_abs=dict(max_abs),source_top2_matches=source_matches,
                        traffic=dict(traffic),sync=buffered,cases=samples,
                        traces=[sha256_file(direct),sha256_file(sync)])
    return dict(receipt=RECEIPT,panel=PANEL,lib=LIB,table=TABLE,prefixes=summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('package','root','ids','output'):parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--prefixes',type=int,choices=range(1,5),nargs='+',default=list(range(1,5)))
    a=parser.parse_args();report=audit(a)
    with a.output.open('x') as f:json.dump(report,f,sort_keys=True,allow_nan=False)
    for p,r in report['prefixes'].items():print(2*p,'bit:',r['matched_positions'],'positions,',r['traffic']['packets'],'reads')
