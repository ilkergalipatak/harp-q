"""Replay the eight cold opening runs from raw events, logits, kernel traces and retained weights."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
from statistics import median
import numpy as np
from audit_compact_budget import bound,read,require
from audit_memory_envelope import packet_plan
from harpq.chunk_container import ChunkedContainerReader
from harpq.demand_witness import sample_reads,full_scan_reads,opening_pair,long_pair,weight_traffic
from harpq.integrity import sha256_file
from harpq.memory_envelope import measured_intervals
from harpq.repaired_envelope import PACKAGE,DEMAND_TABLE,UPPER_IDS,CONTROL,case
from harpq.repaired_envelope import spans
from run_mistral_pilot import save


ORACLE='8b72bb2244434bd0e27abbab2e01c1c6d7392bc8cd43115e8cdf15920cb96f72'


def audit(a):
    full=a.root/'fixtures/full';weights=full/'weights'
    receipt=read(bound(full/'receipt.json',PACKAGE))
    catalog=read(bound(weights/'manifest.json',receipt['manifest_sha256']))
    bound(a.root/'prefix-control',CONTROL)
    bound(weights/'demand.sha256',DEMAND_TABLE)
    oracle=read(bound(a.oracle/'report.json',ORACLE))
    ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)[0,:16].tolist()
    pages=sum((f.stat().st_size+4095)//4096 for f in full.rglob('*') if f.is_file())
    with ChunkedContainerReader(weights,trusted_demand_sha256=DEMAND_TABLE) as reader:
        name=catalog['matrices'][0]['id']
        sample=sorted((r.stage,(r.pack_name,r.offset,(r.length+4095)//4096*4096))
                      for r in reader.records if r.metadata['matrix_id']==name and
                      r.metadata['chunk_index']==0 and r.stage<2)
    traces={}
    for n in (0,2):
        trace=a.traces/f'sample-{n}.strace'
        packets=sample_reads(trace.read_text().splitlines(),weights)
        require(packets==[v for _,v in sample[:n]] and len(packets)==n,'wrong pack-read trace')
        traces[str(n)]=dict(source=sha256_file(trace),packets=packets)
    seen=set();last=0;rows=[];hashes={}
    lib=sha256_file(a.library)
    portable=None
    arms=[('eager','A'),('demand','A'),('demand','B'),('eager','B')]
    if getattr(a,'portable_library',None):
        portable=sha256_file(bound(a.portable_library,'46d5e831ce66e282c8817600487597d741afb22d7a5e8b613656396b0fa32db0'))
        require(portable!=lib,'same control binary')
        arms=[('eager','A'),('fast','A'),('demand','A'),('demand','B'),('fast','B'),('eager','B')]
        trace=a.traces/'eager.strace'
        summary=full_scan_reads(trace.read_text().splitlines(),weights,{p['name']:p['size'] for p in catalog['packs']})
        traces['fast']=dict(source=sha256_file(trace),**summary)
    long=getattr(a,'long_oracle',None)
    oracle_sha=ORACLE
    if long:
        require(portable is not None,'missing portable control')
        oracle=read(long/'report.json');oracle_sha=sha256_file(long/'report.json')
        require((oracle['mode'],oracle['ids'],oracle['package'],oracle['library'])==
                ('opening32',UPPER_IDS,PACKAGE,'2270412041b6a9573460f167ff78ae281f76667dfcb87f05edd4bd830b767002'),
                'wrong long dense replay')
        arms=[('fast','A'),('demand','A'),('demand','B'),('fast','B')]
    @lru_cache(maxsize=None)
    def plan(ram,warm,p):return packet_plan(catalog,256,ram,warm,True,stages=p)[0]
    for host in ((2,) if long else (2,4)):
        _,ram,_=case(host,'harp')
        dense=np.load(bound((long or a.oracle)/f'host{host}.npy',oracle['reports'][str(host)]['logits']),allow_pickle=False)[0]
        for mode,rep in arms:
            name=f'{mode}{host}{rep}';d=a.root/(('long-' if long else '')+name);s=read(d/'scope.json');u=read(d/'native.json')
            require((s['arm'],s['opening'],s['host_gib'],s['cache_mib'],s['launch']>last,s['limit'],s['gpu_mib'],
                     s['swap'],s['rc'],s['ids'],s['cold_resident_pages'],s['file_pages'],s['repaired_study'],
                     s['fixture_control'],s['aligned_read_budget_bytes'],s['sources'],s['ram_layout'])==
                    ('harp',mode,host,[256,ram],True,host<<30,2560,0,0,ids,0,pages,PACKAGE,CONTROL,4<<30,'extent','compact')
                    and s['events']['oom']==s['events']['oom_kill']==0 and 0<s['peak']<=s['limit']
                    and s['cgroup'].endswith('.service') and s['cgroup'] not in seen,'invalid memory or fixture controls')
            seen.add(s['cgroup']);bound(d/'stderr',s['stderr'])
            clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',(d/'logs/server.log').read_text()))
            events=[list(map(int,v.split())) for v in bound(d/'stdout',s['stdout']).read_text().splitlines()]
            times=measured_intervals(events,u['io'],u['probe'],s['launch'],sustained=bool(long));last=events[-1][-1]
            pos=15+len(events)
            require(len(clients)==1 and (u['receipt'],u['opening'],u['ids'],u['events'],u['library'],u['kv_bytes'])==
                    (PACKAGE,mode,ids,events,(portable if portable and mode=='eager' else lib),pos*262144) and 0<u['session_ns']<=times['setup_ns']
                    and 0<=u['session_read_bytes']<=times['read_bytes_at_ready'],'invalid native run')
            if portable:
                require(u.get('pack_hash_backend')==(None if mode=='eager' else 'openssl'),'wrong compiled verifier')
                pack_bytes=traces['fast']['bytes']
                require((u['session_read_bytes']>=pack_bytes if mode!='demand' else u['session_read_bytes']<pack_bytes//100)
                        and pack_bytes==7591690240,'wrong constructor block reads')
            z=np.load(bound(d/'logits.npy',u['logits']),allow_pickle=False)
            require(z.shape==dense.shape==(pos,32000) and z.dtype==dense.dtype==np.float32
                    and np.allclose(z,dense,atol=.002,rtol=.002) and np.array_equal(z.argmax(-1),dense.argmax(-1))
                    and z[15:].argmax(-1).tolist()==times['tokens'] and (long or 2 not in times['tokens'])
                    and hashes.setdefault(host,u['logits'])==u['logits'],'changed token or logit trajectory')
            require(len(u['steps'])==len(u['read_steps'])==len(u['block_reads'])==1+len(events),'incomplete trajectory')
            if long:
                g=oracle['reports'][str(host)]
                require(s['sustained'] and u['sustained'] and g[name]['source']==sha256_file(d/'native.json')
                        and g['spans']==[list(x) for x in spans(host,pos)]
                        and u['kv_trace']==[x*262144 for x in [8,*range(16,pos+1)]],'wrong long KV or oracle')
            for i,(counter,step,observed) in enumerate(zip(u['steps'],u['read_steps'],u['block_reads'],strict=True)):
                quotes=[plan(ram,i>0,p)['ssd_physical'] for p in (1,2,3,4)]
                p=max(p for p in (2,3) if quotes[p-1]<=4<<30)
                require(p==(3 if host==4 and i else 2) and counter==plan(ram,i>0,p)
                        and step['prefix']==p and step['quotes']==quotes and step['fallback_projections']==0
                        and step['charged']==step['completed']==quotes[p-1]<=observed,'invalid packet path')
            rows.append(dict(name=d.name,**times,session_ns=u['session_ns'],session_read_bytes=u['session_read_bytes'],
                             decode_median_ns=median(times['decode_ns']) if times['decode_ns'] else None,native=sha256_file(d/'native.json'),
                             scope=sha256_file(d/'scope.json'),logits=u['logits'],max_abs=float(abs(z-dense).max())))
            if portable:
                rows[-1].update(weight_traffic=weight_traffic(u['steps']),cgroup_peak=s['peak'],
                                block_bytes_through_last_token=u['io'][-1])
    comparisons={}
    if portable:
        by_name={r['name']:r for r in rows}
        for host in ((2,) if long else (2,4)):
            for rep in ('A','B'):
                comparisons[f'{host}{rep}']=(long_pair(by_name[f'long-fast{host}{rep}'],by_name[f'long-demand{host}{rep}'])
                         if long else opening_pair({m:by_name[f'{m}{host}{rep}'] for m in ('eager','fast','demand')}))
    return dict(oracle=oracle_sha,table=DEMAND_TABLE,library=lib,traces=traces,rows=rows,
                **({'portable_library':portable,'comparisons':comparisons} if portable else {}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--portable-library',type=Path,help='include and verify the accelerated full-scan arm')
    p.add_argument('--long-oracle',type=Path,help='audit the separate EOS/32-token 2 GiB experiment')
    for k in ('root','traces','library','ids','oracle','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();save(a.out,audit(a))
