"""Score the sealed development panel, or an explicitly registered external down-cell chunk."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
import torch
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_device import expand
from harpq.mistral_cell_pack import wire_name,projection_scope,down_levels
from harpq.mistral_cells import decode
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS,names
from harpq.physical_cohort import prompt_pins
from harpq.qlang import layout
from harpq.qswap import MAP
from harpq.qconfirm import chunk_pin
from qgroup_study import CRC,GPU,MANIFEST,write
from qlayer_model import BandEngine,attach_model,score_windows

CELL_SCORES={'control':'029a8486fcb26fa7aa2e69b6acaf2de5683bff21bb4c0921491c2fe7282c20cc',
             'cells':'f52111a8b53982b89d23a83c1feb0397220d85c10d94ebb8578463be851e6ee6'}


def route_tape(a):
    ref=json.loads(bound_bytes(a.natural,CELL_SCORES[a.route_source],65536))
    expected=ref['batches'][1]['selections']
    if ref['mode']!=a.route_source or ref['batches'][1]['arm']!='micro':raise ValueError('wrong natural route receipt')
    def use(i,choices):
        from hashlib import sha256
        h=expected[str(i)]['hash'];path=a.tapes/f'layer-{i}.bin'
        if choices.shape!=(64,64,59):raise ValueError('tape geometry')
        if a.mode==a.route_source:
            data=choices.astype('<u2').tobytes()
            if sha256(data).hexdigest()!=h:raise ValueError('captured natural ranks changed')
            with path.open('xb') as f:f.write(data)
            return None
        return np.frombuffer(bound_bytes(path,h,64*64*59*2),'<u2').reshape(choices.shape)
    return use


class Cells(BandEngine):
    def apply(self,n,x,levels):
        if hasattr(self,'down_seen') and n.endswith('.down_proj'):
            if n in self.down_seen or len(levels)!=1:raise ValueError('unexpected down acquisition')
            self.down_seen[n]=levels[0]
        if n not in self.new:return super().apply(n,x,levels)
        m=self.new[n];r,c=m['shape']
        ws={d:torch.empty((r,c),device='cuda') for d in levels}
        for row,parts,bytes_read in read_matrix(self.cellroot,wire_name(n),m,max(levels),self.crc):
            if len(parts)!=max(levels):raise ValueError('missing candidate residual')
            self.read+=bytes_read
            for d,w in ws.items():
                v=expand(parts[:d],c,self.shifts)
                if not row and not np.array_equal(v.cpu().numpy(),decode(parts[:d],c)):raise ValueError('stripe mismatch')
                w[row:row+128].copy_(v)
        return {d:torch.nn.functional.linear(x,w) for d,w in ws.items()}


@torch.inference_mode()
def score(a,engine_type=Cells):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pin=prompt_pins('dev')[0]
    if a.selector_check:
        from harpq.mc1_selector_contrast import arms,fixed_receipt
        if not a.external or a.role!='down' or a.mode!='cells' or a.route_source:
            raise ValueError('selector comparison is only for the sealed external MC1 down pack')
        selected=arms(a.selector_check,a.chunk)
    else:selected=('micro',) if a.route_source or a.external else ('staticmicro','micro')
    if a.phase_policy:
        if a.selector_check or a.route_source or a.role!='down' or a.mode!='cells' or a.external:
            raise ValueError('isolated development phase arm only')
        selected=(a.phase_policy,)
        if a.phase_policy=='prompt16':
            prior=json.loads(bound_bytes(a.phase_parent,'62ac6b59c5d38a38029295049479f8873eaf41ebfbaa8c9c0d6b89d2ba19ab4f',65536))
            if prior['passed'] is not False or prior['pack']!=a.cellpin:raise ValueError('wrong failed primary')
    if a.external_targets and (not a.external or a.role!='down' or a.mode!='cells' or
                               a.phase_policy or a.selector_check or a.route_source):
        raise ValueError('only natural external down MC1 may disclose targets')
    if a.external:
        qualified=json.loads(bound_bytes(a.admission,'ea40796c07756509ad7050829a7edba84661cd1a8668af14fc0ab66efcfd2d06',65536))
        if (a.role!='down' or a.route_source or (a.external=='play')!=bool(a.second_seal)
                or qualified['advance'] is not True or qualified['pack']!=a.cellpin
                or (a.external=='play' and a.second_seal!='72a31c551fd75caf44ab3671b53f89eb8cd3ea56c7592dd2f6c04a23b5099541')
                or (a.mode=='control' and a.chunk!=0)):raise ValueError('unregistered external configuration')
        pin=chunk_pin(a.seal,a.chunk,a.second_seal)
    ids=np.load(BytesIO(bound_bytes(a.panel,pin,65536)),allow_pickle=False)
    original=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20));idx=original['matrices']
    if ids.shape!=(64,65) or ids.dtype!=np.int64 or set(idx)!=names(True)[0] or sha256_file(a.crc)!=CRC:
        raise ValueError('wrong development inputs')
    e=engine_type(a.packs,idx,native_checksum(a.crc));e.new={};e.sizes=[472]*32
    with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as z:
        for i,(p,s) in enumerate(zip(z['p'],z['s'],strict=True)):layout(p,s,14336,924);e.maps[i]=(p,s)
    if a.selector_check:
        fixed_plan={i:fixed_receipt(e.maps[i][1]) for i in range(32)}
    if a.mode=='cells':
        m=json.loads(bound_bytes(a.cellroot/'manifest.json',a.cellpin,65536))
        e.new=m['matrices'];e.cellroot=a.cellroot
        if ((m['format'],m['original'],m['shards'])!=('MC1',MANIFEST,{k:list(v) for k,v in SHARDS.items()})
                or set(e.new)!=projection_scope(a.role)[0]):raise ValueError('wrong candidate identity')
        for n,v in e.new.items():
            if (v['size']!=idx[n]['size'] or v['shape']!=idx[n]['shape'] or v['shape']!=projection_scope(a.role)[1]):
                raise ValueError('changed stage budget or geometry')
            cols=v['shape'][1]
            # Qualify all depths, even when a particular layer does not request W8.
            for row,parts,_ in read_matrix(a.cellroot,wire_name(n),v,4,e.crc):
                if len(parts)!=4:raise ValueError('incomplete sealed candidate')
                if row==0:
                    for d in range(1,5):
                        if not np.array_equal(expand(parts[:d],cols,e.shifts).cpu().numpy(),decode(parts[:d],cols)):
                            raise ValueError('full-prefix device witness')
    net,state,order,_,_=attach_model(a.model,idx,e);batches=[];windows={};down_plan={}
    if a.role=='down' and a.route_source:raise ValueError('up-only tape cannot be applied to down experiment')
    if a.route_source:e.route_tape=route_tape(a)
    for arm in selected:
        e.reset();e.depths={};state.prefix=arm;state.names.clear()
        if a.phase_policy:e.phase_hashes={}
        if a.role=='down':e.down_seen={}
        y=net(input_ids=torch.from_numpy(ids[:,:64].copy()).cuda(),use_cache=False)
        if (state.names!=order or len(order)!=224 or e.gate is not None or y.past_key_values is not None or
                y.logits.shape!=(64,64,32000) or e.read!=sum(sum(idx[n]['size'][:e.depths[n]]) for n in order)):
            raise ValueError('incomplete graph or unmatched bytes')
        if a.phase_policy or a.external_targets:
            target=score_windows(y.logits,ids,per_target=True)
            windows[arm]=np.asarray(target,dtype='f8').mean(1).tolist()
        else:windows[arm]=score_windows(y.logits,ids)
        del y
        if a.selector_check and arm=='staticmicro' and e.selections!=fixed_plan:
            raise ValueError('actual fixed band order, number of pages or extents differs from calibration')
        if a.role=='down':down_plan[arm]=down_levels(e.down_seen)
        batches.append(dict(arm=arm,calls=len(order),dense_file_bytes=e.read,selections=e.selections))
        print('completed',arm,flush=True)
    extra=dict(route_source=a.route_source,natural=CELL_SCORES[a.route_source]) if a.route_source else {}
    if a.role=='down':extra.update(role='down',down_depths=down_plan)
    if a.external:extra.update(external=a.external,chunk=a.chunk)
    if a.selector_check:extra['selector_check']=a.selector_check
    if a.external_targets:extra['target_losses']=target
    if a.phase_policy:extra.update(phase_policy=a.phase_policy,target_losses=target,phase_hashes=e.phase_hashes)
    if hasattr(e,'down_leaves'):extra['down_leaves']=e.down_leaves
    write(a.out/'result.json',dict(**extra,mode=a.mode,pack=a.cellpin,original=MANIFEST,map=MAP,panel=pin,gpu=GPU,
          idle=idle,scope=cg.name,peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text(),
          boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),batches=batches,windows=windows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('control','cells'))
    for k in ('panel','model','packs','crc','maps','cellroot','out'):p.add_argument(k,type=Path)
    p.add_argument('cellpin')
    p.add_argument('--role',choices=('up','down'),default='up')
    p.add_argument('--external',choices=('wiki','play'));p.add_argument('--chunk',type=int,choices=range(8))
    p.add_argument('--external-targets',action='store_true')
    p.add_argument('--seal',type=Path);p.add_argument('--second-seal')
    p.add_argument('--admission',type=Path)
    p.add_argument('--selector-check',choices=('dynamic','fixed','repeat'))
    p.add_argument('--phase-policy',choices=('staticmicro','micro','phase16','prompt16'))
    p.add_argument('--phase-parent',type=Path)
    p.add_argument('--route-source',choices=('control','cells'));p.add_argument('--tapes',type=Path)
    p.add_argument('--natural',type=Path)
    with wsl.gpu_lock(GPU):score(p.parse_args())
