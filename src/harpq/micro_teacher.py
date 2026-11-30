"""Causal matched-history adapter; supervisor withholds the last scoring target."""
import numpy as np
from io import BytesIO
from .lazy_experts import bound_bytes
from .qconfirm import PANEL

PANELS={'wiki':PANEL,'play':'5bbee6dc7787fae9c68822ebdb6b76f2986e7ad09011bb1d6dd1447e772c1a90'}
SENTINELS=(64,192,320,448)

def sentinel_jobs():
    return [(k,row,role) for j,row in enumerate(SENTINELS)
            for k in (('wiki','play') if j%2==0 else ('play','wiki')) for role in ('dense','physical')]


def sentinel_summary(rows):
    import math
    if set(rows)!=set(SENTINELS):raise ValueError("incomplete four-window source")
    data=list(rows.values())
    if any(not math.isfinite(r[k]) or r[k]<0 for r in data for k in ('physical_nll','external_nll','archived_harp_nll')):
        raise ValueError("invalid loss")
    delta=sum(r['physical_nll']-r['external_nll'] for r in data)/len(data)
    return dict(windows=len(data),targets=64*len(data),strict_rows=sum(r['strict'] for r in data),
                archive_matched_rows=sum(abs(r['physical_nll']-r['archived_harp_nll'])<=1e-4 for r in data),
                delta_nll_vs_external=delta,ppl_pct_vs_external=100*math.expm1(delta))


def panel_row(path,key,row):
    if type(row) is not int or row not in (0,*SENTINELS):raise ValueError("not a registered teacher row")
    a=np.load(BytesIO(bound_bytes(path,PANELS[key],1<<20)),allow_pickle=False)
    if a.dtype!=np.int64 or a.shape!=(512,65):raise ValueError("wrong confirmation panel")
    return a[row].tolist()


def first_row(path,key):
    return panel_row(path,key,0)


def parse_inputs(text):
    ids=list(map(int,text.split()))
    if len(ids)!=64 or not all(0<=x<32000 for x in ids):raise ValueError("expected exactly 64 token IDs")
    return ids


def row_loss(logits,ids):
    from .mistral_quality import token_losses
    if logits.shape!=(64,32000) or len(ids)!=65:raise ValueError("expected 64 shifted targets")
    return float(token_losses(logits[None],np.asarray(ids[1:])[None]).mean())


def oracle_inputs(text,prefix_only):
    ids=parse_inputs(text)
    return ids[:16] if prefix_only else ids


def block_jobs():
    return [(2,'wiki',False),(4,'play',False),(4,'wiki',False),(2,'play',False),
            (4,'wiki',True),(4,'play',True)]


def block_history(row,reverse):
    if len(row)!=65 or type(reverse)!=bool or any(type(x)!=int or not 0<=x<32000 for x in row):
        raise ValueError('expected sealed 65-ID row and suffix policy')
    return row[:16]+(row[16:64][::-1] if reverse else row[16:64])


class Teacher64:
    def __init__(self,ids,*,block=False):
        if type(block)!=bool or len(ids)!=64 or not all(type(x) is int and 0<=x<32000 for x in ids):
            raise ValueError("invalid fixed history")
        self.history=tuple(ids);self.inputs=ids[:] if block else ids[:16];self.pos=None

    def ready(self):
        if self.pos is not None:raise ValueError("duplicate ready")
        self.pos=0

    def accept(self,pos,fed,predicted):
        if (self.pos!=pos or not 0<=pos<len(self.inputs) or fed!=self.inputs[pos]
                or type(predicted)!=int or not 0<=predicted<32000):raise ValueError("invalid teacher step")
        self.pos+=1
        if len(self.inputs)==self.pos<64:self.inputs.append(self.history[self.pos])
