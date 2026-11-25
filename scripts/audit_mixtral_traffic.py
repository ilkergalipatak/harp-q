"""Match direct I/O on both expert paths to immutable v2 packet locations and actual router outputs."""
import argparse
import json
import mmap
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

from audit_mixtral_block import audit as audit_block
from check_routed_experts import nominal,require
from harpq.checkpoint_block import MOE,checkpoint_calls
from harpq.chunk_container import ChunkedContainerReader
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.routed_experts import split_read_evidence


def verify_trace(lines,plan):
    def entries():
        for line in lines:
            if line.startswith('harpq_'):
                tag,*fields=line.split()
                yield (tag,*map(int,fields))
    for i,(observed,expected) in enumerate(zip_longest(entries(),plan)):
        if observed!=expected:raise ValueError(f'direct I/O witness differs at record {i}: {observed} != {expected}')


def inventory(package,receipt):
    groups=json.loads(bound_bytes(package/'experts/expert-set.json',receipt['catalog'],65536))['experts']
    packets={};layouts={};files=set()
    for folder,digest in [(package/'attention',receipt['attention']),*[(package/'experts'/f'expert-{i}',v['manifest_sha256'])
                                                                       for i,v in enumerate(groups)]]:
        bound_bytes(folder/'manifest.json',digest,65536)
        with ChunkedContainerReader(folder) as reader:
            known={}
            for n in reader.layouts:
                require(n not in layouts,'duplicate matrix across packages')
                layouts[n]=reader.layout(n)
            for rec in reader.records:
                if rec.pack_name not in known:
                    st=(folder/rec.pack_name).stat();file=(st.st_dev,st.st_ino)
                    require(file not in files,'ambiguous pack identity')
                    files.add(file);known[rec.pack_name]=file
                key=(rec.metadata['matrix_id'],rec.stage,rec.metadata['chunk_index'])
                require(key not in packets,'duplicate packet identity')
                packets[key]=('harpq_extent',*known[rec.pack_name],rec.offset,((rec.length+4095)//4096)*4096)
    return layouts,packets


def audit(a):
    root=a.root;d=root/'package'
    args=SimpleNamespace(package=d,receipt_sha=a.receipt_sha,kind=a.kind,library=a.library,
                         **{m:root/m for m in ('stream','oracle','original')})
    base=audit_block(args)  # independently checks the streamed execution against both dense references
    r=json.loads(bound_bytes(d/'receipt.json',a.receipt_sha,65536));layouts,packets=inventory(d,r)
    pages=sum((f.stat().st_size+mmap.PAGESIZE-1)//mmap.PAGESIZE for f in d.rglob('*') if f.is_file())
    normal=json.loads((root/'stream/report.json').read_text());arms={}
    for arm in ('stream','all-experts'):
        folder=root/arm;report=json.loads((folder/'report.json').read_text())
        require(report['mode']==arm and all(report[k]==normal[k] for k in ('kind','receipt','device','torch','library'))
                and set(report['data'])==set('1234') and (root/('cold-'+arm)).read_text().strip()==f'cold pages: {pages}'
                and pages>0,'mismatched hardware, cold fixture, prefix or run identity')
        out={}
        def transcript():
            for p in range(1,5):
                row=report['data'][str(p)];ref=normal['data'][str(p)]
                require(row['hashes']==ref['hashes'] and len(row['steps'])==2,'different output, KV or router')
                for k,h in row['hashes'].items():
                    require(sha256_file(folder/f'p{p}-{k}.npy')==h,'unbound control tensor')
                steps=[];lru=[];opens=[0]*8
                for pos,s,rs in zip((0,3),row['steps'],ref['steps'],strict=True):
                    routes=rs['routes']  # validated against dense top-2 by audit_block
                    require(s['routes']==routes,'control routing changed')
                    yield ('harpq_moe_begin',p,pos)
                    expected=[];expert_bytes=expert_h2d=0
                    for n,width in checkpoint_calls(routes,all_experts=arm=='all-experts'):
                        c=dict(name=n,rows=width,**nominal(layouts[n],p));expected.append(c)
                        if n.startswith(MOE):
                            e=int(n.removeprefix(MOE).split('.')[1])
                            expert_bytes+=c['ssd_physical'];expert_h2d+=c['weight_h2d']
                            if e not in lru:
                                if len(lru)==2:lru.pop(0)
                                opens[e]+=1
                            else:lru.remove(e)
                            lru.append(e)
                        for stage in range(p):
                            for chunk in range(layouts[n].chunk_count):yield packets[n,stage,chunk]
                    yield ('harpq_moe_end',p,pos)
                    require(s['calls']==expected and s['opens']==opens,'wrong native calls, rows or expert opens')
                    direct=[c['ssd_physical'] for c in expected]
                    # A cache-cold expert's *verification* may add buffered reads to the process counter.
                    split_read_evidence(direct,s['per_call_block_reads'],s['block_reads'],first=True)
                    steps.append(dict(routes=routes,expert_ssd=expert_bytes,expert_h2d=expert_h2d,
                                      direct_bytes=sum(direct),process_block_bytes=s['block_reads'],
                                      weight_h2d=sum(c['weight_h2d'] for c in expected),opens=list(opens)))
                out[p]=steps
        trace=root/(arm+'.trace')
        with trace.open() as f:verify_trace(f,transcript())
        arms[arm]=dict(prefixes=out,trace_sha256=sha256_file(trace),report_sha256=sha256_file(folder/'report.json'))
    savings={}
    for p in range(1,5):
        rows=[]
        for s,e in zip(arms['stream']['prefixes'][p],arms['all-experts']['prefixes'][p],strict=True):
            used=len(set(v for pair in s['routes'] for v in pair))
            require(all(8*s[k]==used*e[k] for k in ('expert_ssd','expert_h2d')) and
                    e['direct_bytes']-s['direct_bytes']==e['expert_ssd']-s['expert_ssd'] and
                    e['weight_h2d']-s['weight_h2d']==e['expert_h2d']-s['expert_h2d'],'not a pure expert-traffic difference')
            rows.append(dict(distinct_experts=used,avoided_expert_direct=e['expert_ssd']-s['expert_ssd'],
                             avoided_weight_h2d=e['expert_h2d']-s['expert_h2d']))
        savings[p]=rows
    return dict(kind=a.kind,receipt=a.receipt_sha,library=sha256_file(a.library),cold_pages=pages,
                block_parity=base,arms=arms,savings=savings)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=('fixture','pretrained'),required=True)
    p.add_argument('--receipt-sha',required=True)
    for k in ('root','library','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();out=audit(a)
    with a.output.open('x') as f:json.dump(out,f,sort_keys=True,allow_nan=False)
    print(a.kind,'verified direct reads; W6 prefill/decode:',out['savings'][3])
