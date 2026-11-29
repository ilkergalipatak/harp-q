"""Training-only selection of Q6 last planes; no validation signal in the policy."""
import re
import numpy as np


def panel_passes(vs_full,vs_external,vs_complement):
    if not np.isfinite([vs_full,vs_external,vs_complement]).all():raise ValueError('invalid upper bounds')
    return bool(max(vs_full,vs_external)<=np.log1p(.01) and vs_complement<0)


def visible_files(meta,omit):
    drop=set(omit);index=meta['index']
    if len(drop)!=len(omit) or not drop<={n for n,v in index.items() if n.startswith('blk.') and v['kind']=='Q6_K'}:
        raise ValueError('cannot omit this tail')
    files={'manifest.json',*meta['norms']}
    for n,v in index.items():
        d={'Q4_K':2,'Q6_K':3}[v['kind']]-int(n in drop)
        files.update(f'{n}.{i}' for i in range(d))
    if any(not re.fullmatch(r'[a-zA-Z0-9_.]+',n) or n in ('.','..') for n in files):
        raise ValueError('invalid mount inventory')
    return sorted(files)


def select_tails(full, singles):
    base=np.asarray(full,dtype='f8')
    if base.shape!=(32,) or not np.isfinite(base).all():raise ValueError('invalid fit baseline')
    groups={'attn_v':[], 'ffn_down':[]}
    for n,row in singles.items():
        m=re.fullmatch(r'blk\.(0|[1-9]\d?)\.(attn_v|ffn_down)\.weight',n)
        v=np.asarray(row,dtype='f8')
        if not m or int(m[1])>=32 or v.shape!=base.shape or not np.isfinite(v).all():
            raise ValueError('invalid single-tail intervention')
        groups[m[2]].append((float(np.mean(v-base)),int(m[1]),n))
    if any(len(g)!=16 for g in groups.values()):raise ValueError('incomplete role coverage')
    chosen=[];other=[];pred=0.
    for g in groups.values():
        order=sorted(g);chosen.extend(x[2] for x in order[:8]);other.extend(x[2] for x in order[8:])
        pred+=sum(x[0] for x in order[:8])
    return sorted(chosen),sorted(other),pred
