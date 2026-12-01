"""One W6 arm of the sealed full-model development comparison, not a decode benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from harpq import mixtral_wsl as wsl
from harpq.anchor_native import CompactReader
from harpq.anchor_packets import decode_stripe
from harpq.down_generation import PACK
from harpq.gate_table_dev import stripes
from harpq.gate_table_reader import GateReader
from harpq.gate_table_wire import TABLE
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import FIT, catalog
from harpq.mistral_gate_scale import GATES
from harpq.mistral_gate_tail_table import reconstruct
from qgroup_study import GPU, MANIFEST, write
from score_mistral_cells import Cells, score

WITNESS = '7748817699a0d9f234dc767939963d28d3d1705a330e165de75f4f360ae382c0'
PAGE = '70c82fdac15bad046375d35720810490a054107822db6b2b3df442a984e75372'


def worker(a, ledger, route_hook=None):
    class GateW6(Cells):
        def __init__(self, packs, idx, crc):
            super().__init__(packs,idx,crc)
            if route_hook is not None:self.route_tape=route_hook
            root=a.packs
            gates={n:idx[n] for n in GATES}
            if a.arm!='original':
                root=a.fit
                gates=catalog(a.fit/'manifest.json',MANIFEST)
            if a.arm=='table':
                source=json.loads(bound_bytes(a.overlay/'manifest.json',a.pin,65536))
                witness=json.loads(bound_bytes(a.witness/'manifest.json',WITNESS,8192))
                new=source['matrices']
                if ((source['format'],source['table'],source['page'],source['lower'])!=('HQGT0001',TABLE,PAGE,FIT)
                    or set(new)!=GATES or set(gates)!=GATES or any(new[n]!=m for n,m in witness['matrices'].items())
                    or any(new[n]['sha'][:2]!=gates[n]['sha'][:2] for n in GATES)):
                    raise ValueError('unqualified candidate or changed lower prefix')
                gates=new
                self.greader=GateReader(a.overlay,gates,table_pin=TABLE,page_pin=PAGE,checksum=crc)
            else:
                self.greader=CompactReader(root,gates,checksum=crc)
            if set(gates)!=GATES or any(m['shape']!=[14336,4096] or m['size']!=idx[n]['size'] for n,m in gates.items()):
                raise ValueError('gate geometry or stage costs changed')
            self.stage=np.empty(self.greader.max_payload,'u1')

        def linear(self,n,x,arm):
            if n not in GATES: return super().linear(n,x,arm)
            if n in ledger or self.gate is not None or arm!='micro' or x.shape!=(64,64,4096):
                raise ValueError('invalid gate order or arm')
            used,bill,size=self.greader.load(n,3,self.stage)
            if (used,bill,size)!=(3,46333952,44957696): raise ValueError('incomplete W6 gate read')
            self.read+=bill
            self.depths[n]=3
            w=x.new_empty((14336,4096))
            for j,parts in enumerate(stripes(self.stage[:size],14336,4096,3)):
                v=(reconstruct(parts,4096,self.greader.table) if a.arm=='table' else decode_stripe(parts,4096))
                w[128*j:128*(j+1)].copy_(torch.from_numpy(v))
            y=torch.nn.functional.linear(x,w)
            self.gate=(int(n.split('.')[2]),torch.nn.functional.silu(y))
            ledger[n]=[bill,size,getattr(self.greader,'table_bytes',0)]
            return y
    return GateW6


def run(a):
    for k,v in dict(mode='cells',role='down',cellpin=PACK,phase_policy='micro',external=None,
                    selector_check=None,route_source=None,external_targets=False).items():setattr(a,k,v)
    ledger={}
    hook=None;experiment={}
    if getattr(a,'cross',None) is not None:
        from harpq.gate_route_cross import CELLS,PACK as CROSS_PACK,ROSTER,RouteTape
        if f'{a.arm}-{a.cross}' not in CELLS or (a.arm=='table' and a.pin!=CROSS_PACK):
            raise ValueError('unregistered route cross')
        capture=a.arm==a.cross
        if capture!=(a.tapes is None):raise ValueError('wrong tape source')
        directory=a.out/'tapes' if capture else a.tapes
        if capture:directory.mkdir()
        hashes=json.loads(bound_bytes(a.roster,ROSTER,8192))[a.cross]
        hook=RouteTape(directory,hashes,capture)
        experiment=dict(route=a.cross,roster=ROSTER)
    with wsl.gpu_lock(GPU):score(a,worker(a,ledger,hook))
    if hook is not None and hook.count!=32:raise ValueError('missing crossed layer')
    raw=a.out/'result.json'
    with raw.open() as f: v=json.load(f)
    if (list(ledger)!=[f'model.layers.{i}.mlp.gate_proj' for i in range(32)] or
        v['batches'][0]['dense_file_bytes']!=5396496384+32*(46333952-31195136) or
        any(z[2]!=(4096 if a.arm=='table' else 0) for z in ledger.values())):
        raise ValueError('incomplete development traversal')
    write(a.out/'admission.json',dict(**experiment,arm=a.arm,raw=sha256_file(raw),gates=ledger,
        gate_stage_file=sum(z[0] for z in ledger.values()),table_file=max(z[2] for z in ledger.values()),
        gate_manifest={'original':MANIFEST,'anchor':FIT,'table':a.pin}[a.arm]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=('original','anchor','table'))
    for k in ('panel','model','packs','crc','maps','cellroot','out'):p.add_argument(k,type=Path)
    for k in ('fit','overlay','witness'):p.add_argument('--'+k,type=Path)
    p.add_argument('--pin')
    p.add_argument('--cross',choices=('original','anchor','table'))
    p.add_argument('--roster',type=Path);p.add_argument('--tapes',type=Path)
    run(p.parse_args())
