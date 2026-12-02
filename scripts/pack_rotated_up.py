"""Encode both up packets per output group in the same orthogonal input basis."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from audit_ffn_floor import read
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS,decode_map
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from harpq.rotated_up import descriptor,hadamard,open_descriptor
from harpq.v4_prefix import BOOK,frame,decode_body,open_table
from preflight_v4 import original
from qgroup_study import CRC,GPU
from score_learned_bands import dev
from v4_device import encode_device


def rotate(x,sign,h):
    return ((x.reshape(-1,128)*sign)@h).reshape_as(x)


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    if sha256_file(a.lib)!=CRC:raise ValueError('wrong CRC')
    table=open_table(bound_bytes(a.bank/'table.page',BOOK,4096));cb=dev(table.astype('f4'))
    legacy=read(a.bank/'catalog.json',VBANK,2<<20);maps=read(a.maps/'manifest.json',MAPS)['maps'];crc=native_checksum(a.lib)
    gm=getattr(a,'grams',None)
    if gm:
        from v4_gram_encoder import Encoder
        from harpq.block_codec_fit import INPUT
        fitted=read(gm/'result.json',a.fit_pin,2<<20)
        if fitted['inputs']!=INPUT or fitted['vbank']!=VBANK or len(fitted['grams'])!=32:raise ValueError('wrong Gram training inputs')
        root=bytes.fromhex(BOOK);identity=dict(format='HQGMUP01',gram_fit=a.fit_pin)
    else:
        blob=descriptor();signs=dev(open_descriptor(blob).astype('f4'));h=dev(hadamard().astype('f4'));root=sha256(blob).digest()
        with (a.out/'rotation.page').open('xb') as f:f.write(blob)
        identity=dict(format='HQRUP001',rotation=root.hex())
    layers={};all_stats={}
    with ExitStack() as st:
        by=original(st,a.model)
        for i in range(32):
            tag=f'L{i:02d}';mp=tag+'.coact';ix=dev(decode_map(bound_bytes(a.maps/mp,maps[mp],32768),i).astype('i8'))
            prev=legacy['layers'][str(i)]
            if maps[mp]!=prev['map']:raise ValueError('wrong ordering')
            n=f'model.layers.{i}.mlp.up_proj';key=n+'.weight';raw=by[key].get_tensor(key)
            if tuple(raw.shape)!=(14336,4096) or raw.dtype!=torch.bfloat16:raise ValueError('wrong original up')
            w=raw.cuda().float().index_select(0,ix);del raw
            leaves=[];parents=[];mx=0.;sse=[0.,0.]
            witnesses=[]
            if gm:
                gram=np.frombuffer(bound_bytes(gm/(tag+'.gram'),fitted['grams'][n],65536),'<f4').reshape(1024,4,4)
                if not np.isfinite(gram).all() or not np.array_equal(gram,gram.swapaxes(1,2)) or np.linalg.eigvalsh(gram).min()<.099:
                    raise ValueError('invalid input geometry')
                enc=Encoder(gram,cb)
            probe=torch.arange(4096,device='cuda',dtype=torch.float32).remainder(23)-11
            with (a.out/(tag+'.g0')).open('xb') as base,(a.out/(tag+'.up')).open('xb') as child:
                for k in range(112):
                    sl=w[k*128:(k+1)*128];rr=sl if gm else rotate(sl,signs[i],h);acc=torch.zeros_like(rr);par=root
                    if k==0 and not gm:
                        prod=sl@probe;other=rr@rotate(probe,signs[i],h)
                        mx=float((prod-other).double().norm()/prod.double().norm())
                        if not mx<1e-5:raise ValueError('unquantized rotation mismatch')
                    for j,fd in enumerate((base,child)):
                        if gm:
                            body,term,chk=enc.encode(rr-acc,j,k==0)
                            if chk is not None:witnesses.append(chk)
                        else:body,term=encode_device(rr-acc,cb,j)
                        acc+=term
                        if k==0 and not np.array_equal(decode_body(body,128,4096,table,j),term.cpu().numpy()):
                            raise ValueError('independent prefix decode')
                        rec=frame(n,k*128,0,j,root,par,body,crc);par=sha256(rec).digest();fd.write(rec)
                        if len(rec)!=(LEAF if j else prev['up_bytes']//112):raise ValueError('different packet price')
                        (leaves if j else parents).append(par.hex());sse[j]+=float((rr-acc).double().square().sum())
            layers[str(i)]=dict(map=maps[mp],g0=sha256_file(a.out/(tag+'.g0')),child=sha256_file(a.out/(tag+'.up')),
                                parents=parents,leaves=leaves,base_bytes=(a.out/(tag+'.g0')).stat().st_size,child_bytes=112*LEAF)
            all_stats[str(i)]=dict(weight_sse=sse,**(dict(metric_witness=witnesses) if gm else dict(dot_error=mx)))
            print('gram up layer' if gm else 'rotated up layer',i,flush=True)
    save(a.out/'catalog.json',dict(**identity,parent=VBANK,map=MAPS,book=BOOK,
                                  shards={n:v[1] for n,v in SHARDS.items()},layers=layers))
    save(a.out/'result.json',dict(catalog=sha256_file(a.out/'catalog.json'),stats=all_stats,gpu=GPU,idle=idle,scope=cg.name,
                                  host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('model','maps','bank','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('--grams',type=Path);p.add_argument('--fit-pin');a=p.parse_args()
    if bool(a.grams)!=bool(a.fit_pin):raise ValueError('missing metric provenance')
    with wsl.gpu_lock(GPU):run(a)
