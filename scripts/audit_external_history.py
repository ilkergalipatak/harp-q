"""Replay HARP receipts and two conventional GPU placements. No model weights needed."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from audit_fallback_decode_queue import arrays
from audit_rank_budget import DONOR, GPU, MANIFEST, read, reprice, validate_arrays
from harpq.external_history import clock, external_log, link_screen, prefix_screen, guest_reads
from harpq.integrity import sha256_file
from harpq.mistral_quality import token_losses
from harpq.physical_cohort import PROMPT_DEV


PRIMARY = [(0,2,'Q'),(0,2,'H'),(0,4,'H'),(0,4,'Q'),
           (32,4,'Q'),(32,4,'H'),(32,2,'H'),(32,2,'Q')]
SMALLER = [(32,2,'T'),(32,4,'T'),(0,4,'T'),(0,2,'T')]


def board(path):
    with path.open() as f:
        rows=list(csv.reader(f,skipinitialspace=True))
    if len(rows)<2 or any(len(r)!=3 or r[1]!=GPU or int(r[2])<0 for r in rows):
        raise ValueError('incomplete GPU observations')
    ts=[datetime.strptime(r[0],'%Y/%m/%d %H:%M:%S.%f') for r in rows]
    if any(a>=b for a,b in zip(ts,ts[1:])) or not max(int(r[2]) for r in rows):
        raise ValueError('invalid sample sequence or unused GPU')
    return ts[0],ts[-1],max(int(r[2]) for r in rows)


def audit(root, donors, manifest, panel, *, smaller=True):
    idx=read(manifest,MANIFEST)['matrices']
    if sha256_file(panel)!=PROMPT_DEV: raise ValueError('wrong panel')
    ids=np.load(panel,allow_pickle=False)
    if ids.dtype!=np.int64 or ids.shape!=(64,65): raise ValueError('wrong IDs')
    with (root/'link.csv').open() as f:
        _,link=csv.reader(f,skipinitialspace=True)
    if link[1:6]!=[GPU,'4','16','4','16']: raise ValueError('wrong link evidence')
    cells={};sealed={};scopes=set();end=None
    for row,g,arm in PRIMARY+(SMALLER if smaller else []):
        key=f'r{row}-{g}{arm}'; p=root/key
        start,finish,peak=board(p/'board.csv')
        if end is not None and start<=end: raise ValueError('unordered or overlapping runs')
        end=finish
        if arm=='H':
            dr=donors/f'row-{row}'/'dev-learned'; ref=read(dr/'result.json',DONOR[row],16<<20)
            f=p/'dev-learned'; pin=sha256_file(f/'result.json')
            r=read(f/'result.json',pin,16<<20); raw=arrays(f,r)
            validate_arrays(raw,arrays(dr,ref),64,64,False)
            if (r['arm']!='dev-learned' or r['inputs']!=ids[row,:64].tolist()
                    or r['predictions']!=raw['logits'].argmax(1).tolist()):
                raise ValueError('incorrect H history')
            v=reprice(r,raw,ref,idx,g,True,False)
            stages=[sum(x[3] for x in st['base']) for st in r['steps'][1:]]
            prefixes={tuple(prefix_screen(st,idx)) for st in r['steps'][1:]}
            if len(set(stages))!=1 or len(prefixes)!=1: raise ValueError('unexpected varying base traffic')
            cell=dict(host_peak=v['host_peak'],allocator_peak=v['reserved_peak'],scope=r['scope'],
                      file_h2d=v['warm_file_h2d'],base_h2d=stages[0],body_cqes=v['body_cqes'],
                      capped_parent_h2d=list(prefixes.pop()),
                      clock=clock([(st['start'],st['count'],st['ns']) for st in r['steps']]),
                      outputs=r['out'],receipt=pin)
            z=raw['logits']
        else:
            if (int((p/'cold-pages').read_text())!=1066514 or
                    list(map(int,(p/'input.ids').read_text().split()))!=ids[row,:64].tolist()):
                raise ValueError('contaminated input or unqualified GGUF')
            log=p/'control.log'; cell=external_log(log.read_text(),g,14 if arm=='Q' else 10)
            f=p/'scores.f32'; cell.update(receipt=sha256_file(log),outputs=sha256_file(f))
            z=np.fromfile(f,'<f4').reshape(64,32000)
        scope=cell['scope'].split('/')[-1]
        if scope in scopes: raise ValueError('scope reused')
        scopes.add(scope)
        if sealed.setdefault((row,arm),cell['outputs'])!=cell['outputs']:
            raise ValueError('scores changed across memory budgets')
        nll=token_losses(z[None],ids[row:row+1,1:])[0]
        cell.update(board_sampled_peak_mib=peak,suffix_nll=float(nll[16:].mean()))
        cells[key]=cell
    pairs={}
    for row in (0,32):
        for g in (2,4):
            key=f'r{row}-{g}'; h=cells[key+'H']
            for tag in ('QT' if smaller else 'Q'):
                q=cells[key+tag]; pct=100*float(np.expm1(h['suffix_nll']-q['suffix_nll']))
                mt,pt=(h['clock'][k]/q['clock'][k] for k in ('mean_ms','p95_ms'))
                pairs[key+tag]=dict(ppl_change_pct=pct,mean_ratio=mt,p95_ratio=pt,
                    link=link_screen(h['file_h2d'][1],h['base_h2d'],q['clock']['mean_ms']),
                    no_larger_sampled_control=q['board_sampled_peak_mib']<=h['board_sampled_peak_mib'],
                    advance=bool(pct<=1 and max(mt,pt)<1))
    report=dict(cells=cells,pairs=pairs,advance=all(v['advance'] for k,v in pairs.items() if k.endswith('Q')))
    if smaller:
        io={}
        for g in (4,2):
            key=f'r0-{g}'; p=root/(key+'I'); log=(p/'control.log').read_text()
            start,finish,peak=board(p/'board.csv')
            c=external_log(log,g,14); scope=c['scope'].split('/')[-1]
            if (scope in scopes or start<=end or sha256_file(p/'scores.f32')!=sealed[0,'Q'] or
                (p/'input.ids').read_bytes()!=(root/(key+'Q')/'input.ids').read_bytes() or
                int((p/'cold-pages').read_text())!=1066514):
                raise ValueError('invalid IO replay or output mismatch')
            scopes.add(scope);end=finish
            pre,warm=guest_reads(log)
            hp=root/(key+'H')/'dev-learned'/'result.json'
            r=read(hp,cells[key+'H']['receipt'],16<<20)
            h=[v['guest'] for v in r['steps'][1:]]
            io[str(g)]=dict(control_prefill=pre,control_mean=float(np.mean(warm)),control_zero=warm.count(0),
                            control_range=[min(warm),max(warm)],harp_mean=float(np.mean(h)),harp_range=[min(h),max(h)],
                            logfile=sha256_file(p/'control.log'),sampled_peak_mib=peak)
        report['process_read_bytes']=io
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','donors','manifest','panel'): p.add_argument(k,type=Path)
    p.add_argument('--primary-only',action='store_true'); a=p.parse_args()
    print(json.dumps(audit(a.root,a.donors,a.manifest,a.panel,smaller=not a.primary_only),
                     sort_keys=True,allow_nan=False))
