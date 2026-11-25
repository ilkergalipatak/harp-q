"""Use only inputs and representations sealed for the upper-prefix test."""
import argparse
from pathlib import Path

from audit_compact_budget import bound,read,require
from harpq.upper_holdout import UPPER_PROTOCOL,score_input
from read_budget_gguf import score_gguf
from read_budget_quality import score_bound_ids
from score_repaired_suffix import FAMILY,score_bound

EXE='e21a6a6f35624a85a7734f4976e0a2beb774262a113ffad292b6c43e7d789c2c'
LIB='2270412041b6a9573460f167ff78ae281f76667dfcb87f05edd4bd830b767002'


def score(a):
    p=read(bound(a.inputs/'protocol.json',UPPER_PROTOCOL));bound(a.library,LIB)
    require(p['family']==FAMILY,'different progressive representation')
    file,h=score_input(p,a.mode,a.half);a.ids=bound(a.inputs/file,h)
    if a.mode in ('old','native','repaired'):
        return score_bound(a,h,64,(3,4) if a.mode=='old' else (2,3,4))
    if a.mode=='original':return score_bound_ids(a,a.ids,h)
    bound(a.exe,EXE)
    return score_gguf(a,a.ids,h)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('old','repaired','native','original','q6_k','q4_k_m'))
    p.add_argument('--half',type=int,choices=(0,1))
    for k in ('inputs','library','family','pilot','out','exe','gguf'):
        p.add_argument('--'+k,type=Path,required=k not in ('exe','gguf'))
    a=p.parse_args()
    if a.mode in ('q4_k_m','q6_k') and not (a.exe and a.gguf):p.error('GGUF scorer and model required')
    score(a)
