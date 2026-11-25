"""Evaluate one of four frozen test panels, using the already audited W4 packages unchanged."""
import argparse
from pathlib import Path
from audit_compact_budget import bound,read,require
from harpq.w4_confirmation import CAL_AUDIT,CANDIDATE,PROTOCOL
from score_w4_balance import run


def score(a):
    p=read(bound(a.inputs/'protocol.json',PROTOCOL))
    require(read(bound(a.cal/'final-audit.json',CAL_AUDIT))['receipt']==CANDIDATE,'wrong calibration')
    a.parts=a.cal/'parts';a.receipt_sha=CANDIDATE
    bound(a.parts/'receipt.json',CANDIDATE)
    a.ids=a.inputs/f'panel{a.panel}.npy'
    run(a,ids_sha=p['panels'][a.panel],decode=a.mode=='native')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('original','w4','balanced','native','q4_k_m'))
    p.add_argument('--panel',type=int,choices=range(4),required=True)
    for k in ('pilot','inputs','cal','library','out','exe','gguf'):p.add_argument('--'+k,type=Path,required=k not in ('exe','gguf'))
    a=p.parse_args()
    if a.mode=='q4_k_m' and (a.exe is None or a.gguf is None):p.error('q4_k_m needs --exe and --gguf')
    score(a)
