"""Replay fixed-prefix public CLI evidence without loading a model."""
import argparse
import json
from pathlib import Path
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS
from harpq.repaired_envelope import DEMAND_TABLE


def compare(resident,rows,prefix,limit):
    def validated(events):
        if not events or events[-1].get('event')!='done' or events[-1].get('request')!=0:
            raise ValueError('unfinished request')
        r=events[-1]['result'];ids=r['token_ids']
        if (not 1<=len(ids)<=limit or 2 in ids[:-1] or (len(ids)<limit and ids[-1]!=2)
                or events[:-1]!=[dict(request=0,event='token',position=i,id=t) for i,t in enumerate(ids,1)]
                or (r['model'],r['prefix'],r['cache_mib'],r['opening'],r['trusted_demand_sha256'],
                    r['direct_source'],r['ram_layout'],r['prompt_groups'],r['prompt_tokens'])!=
                   ('mistral-repaired',prefix,[704,256],'demand',DEMAND_TABLE,'extent','compact',[4],4)
                or any(s.get('fallback_projections',0) for s in r['traffic'].values())):
            raise ValueError('different token, packet profile or event stream')
        return dict(r)
    a,b=validated(resident),validated(rows);metrics=b.pop('embedding_rows')
    n=len(a['token_ids'])-1
    if a!=b or metrics!=dict(index_sha256=MISTRAL_INDEX,resident_table_bytes=0,
            h2d_bytes=16384*(len(PROMPT_IDS)+n),payload_bytes=16384*(len(set(PROMPT_IDS))+n)):
        raise ValueError('different results, projection traffic or embedding rows')
    return dict(tokens=a['token_ids'],row_metrics=metrics)


def audit(root):
    out={}
    for p in range(1,5):
        files=[root/(f'cli-{k}.jsonl' if p==2 else f'cli-prefix/{p}-{k}.jsonl') for k in ('resident','rows')]
        out[p]=compare(*[[json.loads(s) for s in f.read_text().splitlines()] for f in files],p,4 if p==2 else 2)
        out[p]['sources']=[sha256_file(f) for f in files]
    if (root/'wrong-index.stdout').stat().st_size or 'unexpected size or SHA-256' not in (root/'wrong-index.stderr').read_text():
        raise ValueError('missing wrong-index negative control')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();r=audit(a.root)
    with a.out.open('x') as f:json.dump(r,f,sort_keys=True)
