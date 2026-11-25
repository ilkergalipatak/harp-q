"""Original and common GGUF representations, scored only on the independently opened confirmation split."""
import argparse
from pathlib import Path
from kv_shift_data import inputs,study
from read_budget_gguf import score_gguf
from read_budget_quality import score_bound_ids


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','pilot','library','exe','budget'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if not study(a.root,'cal',a.library)['gate']['pass']:p.error('confirmation remains sealed')
    h,_=inputs(a.root,'confirm');ids=a.root/'inputs/confirm.npy'
    a.mode='original';a.out=a.root/'original';score_bound_ids(a,ids,h)
    for a.mode,a.gguf in [('q4_k_m',a.budget/'fixtures/q4.gguf'),('q6_k',a.budget/'mistral-q6_k.gguf')]:
        a.out=a.root/a.mode;score_gguf(a,ids,h)
