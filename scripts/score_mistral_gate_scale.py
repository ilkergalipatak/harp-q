"""Numerical development forward only. No external panels, KV or throughput measurement."""
import argparse
from pathlib import Path
import numpy as np
from audit_micro_wire import GPU, MANIFEST, read, require
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import read_matrix, decode_stripe
from harpq.down_generation import PACK
from harpq.integrity import sha256_file
from harpq.mistral_gate_scale import GATES, check_gate_reads, decision
from harpq.mistral_spec import SHARDS
from qgroup_study import write
from qlang_model import Engine
from score_mc1_down_band_dev import verify_common
from score_mistral_anchor import PacketLinear
from score_mistral_cells import Cells, score

ARCHIVED='1cdd430673d9b6311b6ec94261af1d8f35f370b4c3610199b5e148caa7203fc6'


def check_control(v,prior):
    verify_common(v,prior)
    for k in ('target_losses','windows','batches','phase_hashes','down_depths'):
        require(v[k]==prior[k])


def calibrated(root,manifest,actual):
    m=manifest['matrices']
    require(manifest['format']=='HQRA0001-gate-scale-v1' and set(m)==GATES and
            manifest['original']==MANIFEST and manifest['shards']=={k:list(v) for k,v in SHARDS.items()})
    class GateScale(Cells):
        def __init__(self,packs,idx,crc):
            super().__init__(packs,idx,crc)
            self.alt=Engine(root,m,crc)
            for n in sorted(GATES):
                require(m[n]['size']==idx[n]['size'] and m[n]['shape']==idx[n]['shape']==[14336,4096])
                # Qualification reads are outside the single forward's byte bill.
                for row,parts,_ in read_matrix(root,n,m[n],4,crc):
                    require(len(parts)==4)
                    if row==0:
                        for d in range(1,5):
                            gpu=PacketLinear.expand(self,parts[:d],4096).cpu().numpy()
                            require(np.array_equal(gpu,decode_stripe(parts[:d],4096)))

        def apply(self,n,x,levels):
            if n not in m: return super().apply(n,x,levels)
            require(levels==(2,) and n not in actual)
            start=self.alt.read
            result=self.alt.apply(n,x,levels)
            actual[n]=self.alt.read-start
            self.read+=actual[n]
            return result
    return GateScale


def run(a):
    prior=read(a.old,ARCHIVED);check_control(prior,prior)
    for k,v in dict(mode='cells',role='down',cellpin=PACK,phase_policy='micro',external=None,
                    selector_check=None,route_source=None,external_targets=False).items(): setattr(a,k,v)
    actual={}
    if a.arm=='control':
        require(a.alt is None and a.control is None and a.alt_pin is None)
        factory=Cells
    else:
        require(a.alt and a.alt_pin and a.control)
        cpin=sha256_file(a.control);control=read(a.control,cpin);check_control(control,prior)
        manifest=read(a.alt/'manifest.json',a.alt_pin)
        stats=read(a.alt/'weights.json',manifest['weights'])
        require(set(stats)==GATES and all(
            s['weights']==14336*4096 and 0<s['changed_groups']<=s['weights']//128
            and np.isfinite([s['original_sse'],s['candidate_sse']]).all()
            and 0<s['candidate_sse'][1]<s['original_sse'][1] for s in stats.values()))
        factory=calibrated(a.alt,manifest,actual)
    with wsl.gpu_lock(GPU): score(a,factory)
    path=a.out/'result.json';pin=sha256_file(path);v=read(path,pin)
    verify_common(v,prior)
    report=dict(raw=pin,archived=ARCHIVED)
    if a.arm=='control':
        check_control(v,prior);report['reproduced']=True
    else:
        require(control['boot']==v['boot'] and control['scope']!=v['scope'])
        sb=control['batches'][0]['selections'];sa=v['batches'][0]['selections']
        report.update(control=cpin,gate_pack=a.alt_pin,gate_bytes=check_gate_reads(manifest['matrices'],actual),
                      gate_reads=actual,changed_selection_matrices=sum(sb[i]['hash']!=sa[i]['hash'] for i in sb),
                      decision=decision(v['target_losses'],control['target_losses']))
    write(a.out/'verified.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=('control','candidate'))
    for k in ('panel','model','packs','crc','maps','cellroot','out','old'):p.add_argument(k,type=Path)
    p.add_argument('--alt',type=Path);p.add_argument('--control',type=Path);p.add_argument('--alt-pin')
    run(p.parse_args())
