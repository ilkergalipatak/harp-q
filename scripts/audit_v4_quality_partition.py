"""Where is the existing C-panel NLL gap? No training, clocks or new evaluation text."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_live_funded import check
from audit_v4_reuse import ARM,RECEIPTS
from audit_w2_first import evaluate
from harpq.integrity import sha256_file
from harpq.split_purchase import INPUT_C,SEAL_C
from harpq.v4_quality_partition import partition


def run(root):
    p=root/'panel';s=root/'split-confirm';q=root/'split-q4'
    read=lambda f:json.loads(f.read_text())
    check(sha256_file(p/'seal.json')==SEAL_C and sha256_file(p/'targets.npy')==read(p/'seal.json')['targets']
          and sha256_file(s/'result.json')==RECEIPTS['confirm'][0] and
          sha256_file(q/'result.json')=='e44b02709e18d6d39d5259471c4101992c4ba295e6dee29990ec0bee8069ef8d','wrong panel')
    hrec=read(s/'result.json');qrec=read(q/'result.json')
    check(hrec['inputs']==qrec['inputs']==INPUT_C,'different histories')
    ids=np.load(p/'targets.npy',allow_pickle=False)
    hl,ht=evaluate(s,ARM,hrec['pins'][ARM],ids);ql,qt=evaluate(q,'q4',qrec['output'],ids)
    d=(hl-ql)[:,16:];bins=partition(ht[:,16:],qt[:,16:],ids[:,17:],d)
    check(sum(x['n'] for x in bins.values())==3072 and abs(sum(x['sum'] for x in bins.values())-d.sum())<1e-9,'partition')
    return dict(cells=bins,positions=d.size,window_wins=int((d.mean(1)<0).sum()),
                mean_delta=float(d.mean()),ppl=[float(np.exp(z[:,16:].mean())) for z in (hl,ql)])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    print(json.dumps(run(a.root),indent=2,sort_keys=True,allow_nan=False))
