"""Secondary verification: conventional quality at the exact timed CPU/GPU layer split."""
import argparse
from pathlib import Path
from audit_compact_budget import bound,read
from harpq.repaired_envelope import hybrid_layers
from harpq.upper_holdout import UPPER_PROTOCOL,score_input
from read_budget_gguf import score_gguf
from score_upper_holdout import EXE

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('q4_k_m','q6_k'));p.add_argument('--half',type=int,choices=(0,1),required=True)
    for k in ('inputs','gguf','exe','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();bound(a.exe,EXE)
    n,h=score_input(read(bound(a.inputs/'protocol.json',UPPER_PROTOCOL)),a.mode,a.half)
    score_gguf(a,a.inputs/n,h,layers=hybrid_layers(a.mode))
