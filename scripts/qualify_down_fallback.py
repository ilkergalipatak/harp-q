"""Independent full-frame FP64 reference, restricted compact GPU run, and file/H2D reconciliation."""
import argparse
from pathlib import Path
import numpy as np
from budget_scope import cgroup
from harpq.anchor_packets import read_matrix
from harpq.down_fallback import fields,reconstruct,unwire
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cells import decode
from harpq.mixtral_wsl import gpu_lock,verify_admission
from marian_encoder_stage import checksum
from qualify_mc1_band_device import GPU,CASES,NAMES,PACK,RAW,read,array,save,runtime
from qgroup_study import write

TABLE='d84b08417f5e74613b0cc8d0e18318251e4f194e87c0dc11cb844d93d935c56f'
GATE='f7bad2e7c5c63b78f21145e33fa52c91090997c2868470fec283ac1ca5c88472'
FIX='12673876bd16ac92802a5f1da0d69aec19e738cf0064be14067776d512faade5'
OLD='6598800aa574b21cc808db45e352fc4bb14c5f9a797fd07999dc491564bd1ac8'
QUAL='12dafad6ab151c5b3fa55bf18558cecc9101f91acccddced8cb2b3025055d393'


def prepare(a):
    cgroup(2);g=read(a.gate,GATE)
    if not g['advance'] or g['learned']!=TABLE:raise ValueError('not admitted')
    t=unwire(bound_bytes(a.table,TABLE,4096));fx=read(a.fixture/'fixture.json',FIX)
    xs=array(a.fixture/'inputs.npy',fx['inputs'],(2,24,14336),'f4');meta=read(a.pack/'manifest.json',PACK)['matrices']
    original=array(a.fixture/'reference.npy',fx['reference'],(2,50,4096),'f8')
    old=read(a.raw,RAW)['layers'];gold=np.empty_like(original);crc=checksum(a.crc)
    for i,n in enumerate(NAMES):
        d=i+3;x=xs[i,[j for j,k in CASES]].astype('f8')
        masks=[np.unpackbits(np.frombuffer(bytes.fromhex(old[n][k][j]),'u1'),bitorder='little')
               if k!='missing' else np.zeros(224,'u1') for j,k in CASES]
        keep=np.repeat(np.stack(masks),64,axis=1).astype(bool);yes=x*keep;no=x*~keep
        count=0
        for row,parts,_ in read_matrix(a.pack,wire_name(n),meta[n],d,crc):
            if row!=count*128 or len(parts)!=d:raise ValueError('short prefix')
            p=parts[:-1];lo=decode(p,14336).astype('f8');hi=decode(parts,14336).astype('f8')
            corr=reconstruct(*fields(p,14336),t[d-1]).astype('f8')
            selected=yes@hi.T
            np.testing.assert_allclose(selected+no@lo.T,original[i,:,row:row+128],rtol=1e-10,atol=1e-12)
            gold[i,:,row:row+128]=selected+no@corr.T;count+=1
        if count!=32:raise ValueError('missing stripes')
    if not np.all(np.linalg.norm(gold-original,axis=2)>0):raise ValueError('unchanged case')
    write(a.out/'ref.json',dict(table=TABLE,fixture=FIX,gate=GATE,pack=PACK,sha=save(a.out/'gold.npy',gold)))


def execute(a):
    import torch
    from mc1_band_device import BandGEMV
    blob=bound_bytes(a.table,TABLE,4096);unwire(blob);calls=[]
    def operator(path):
        if calls:raise ValueError('upload more than once')
        h=torch.empty(4096,dtype=torch.uint8,pin_memory=True);h.numpy()[:]=np.frombuffer(blob,'u1')
        calls.append(h);return BandGEMV(path,h.cuda(non_blocking=True))
    a.pin=FIX;a.mode='gpu'
    with gpu_lock(GPU),torch.inference_mode():
        v=runtime(a,operator=operator,cuda_pin=a.libpin)
    if len(calls)!=1 or not calls[0].is_pinned():raise ValueError('table not uploaded from pinned memory')
    write(a.out/'raw.json',dict(**v,table=TABLE,table_h2d=4096,table_uploads=1))


def audit(a):
    old=read(a.old/'raw.json',OLD);prev=read(a.old/'verified.json',QUAL)
    r=read(a.run/'raw.json',a.receipt);f=read(a.ref/'ref.json',a.refpin);verify_admission(GPU,r['idle'])
    if (f['table'],f['fixture'],f['gate'],f['pack'])!=(TABLE,FIX,GATE,PACK):raise ValueError('oracle')
    if (prev['receipt']!=OLD or not prev['passed'] or
        (r['table'],r['table_h2d'],r['table_uploads'],r['library'])!=(TABLE,4096,1,a.libpin) or
        any(r[k]!=old[k] for k in ('rows','mode','fixture','timing','input_h2d','validation_d2h')) or
        r['scope']==old['scope'] or not 0<r['peak']<=2<<30):raise ValueError('unmatched restricted runtime')
    gold=array(a.ref/'gold.npy',f['sha'],(2,50,4096),'f8').reshape(100,4096)
    y=array(a.run/'output.npy',r['output'],(100,4096),'f4')
    np.testing.assert_allclose(y,gold,rtol=2e-5,atol=3e-5)
    file=sum(t['prefix'][0]+sum(n for _,n in t['reads']) for t in r['rows'])
    h2d=sum(t['weight_h2d'] for t in r['rows']);missing=[t for t in r['rows'] if t['policy']=='missing']
    if (len(r['rows'])!=100 or len(missing)!=4 or any(t['reads'] or t['leaf_bytes'] for t in missing)
        or (file,h2d)!=(prev['file'],prev['weight_h2d'])):raise ValueError('bad transfer')
    return dict(passed=True,library=a.libpin,ref=a.refpin,receipt=a.receipt,table=TABLE,
        checked=y.size,selected=96,missing=4,file=file,weight_h2d=h2d,table_h2d=4096,
        max_abs=float(np.abs(y-gold).max()),output=r['output'],gold=f['sha'])


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for name,paths,extras in [('prepare','pack fixture raw crc gate table out',''),
        ('execute','fixture pack leaves crc library table out','libpin'),
        ('audit','old ref run','refpin receipt libpin')]:
        s=sub.add_parser(name)
        for k in paths.split():s.add_argument(k,type=Path)
        for k in extras.split():s.add_argument(k)
    a=p.parse_args()
    if a.cmd=='audit':print(json.dumps(audit(a),sort_keys=True,allow_nan=False))
    else:{'prepare':prepare,'execute':execute}[a.cmd](a)
