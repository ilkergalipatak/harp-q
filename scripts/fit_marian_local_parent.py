"""Fit only on even input rows; test against independently decoded odd-row weights."""
import argparse,json,os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from contextlib import ExitStack
import numpy as np
from audit_marian_bands import SEAL
from budget_scope import cgroup,save
from harpq.anchor_packets import unframe,decode_stripe,frame_size
from harpq.down_fallback import fields,moments,fit_table,error,geometry,reconstruct
from harpq.lazy_experts import bound_bytes
from harpq.marian_assets import REVISION
from harpq.marian_frozen_fallback import screen
from harpq.marian_local_parent import gain_bound,training_groups,wire
from marian_encoder_stage import checksum

def stripes(root,seal,i,stages,crc):
    name=f'fc2_{i}'
    with ExitStack() as stack:
        fs=[stack.enter_context((root/f'{name}.{j}').open('rb')) for j in range(stages)]
        for s in range(16):
            p=[];parent=bytes(32)
            for j,f in enumerate(fs):
                blob=f.read(frame_size(512,j));p.append(unframe(blob,name,128*s,512,j,parent,crc))
                parent=sha256(blob).digest()
                if parent.hex()!=seal['frames'][i][j][s]:raise ValueError('wrong frame')
            yield p
        if any(f.read(1) for f in fs):raise ValueError('trailing frames')

def worker(a):
    cg=cgroup(1);crc=checksum(a.crc);train=training_groups();zs=[];tabs=[]
    seal=json.loads(bound_bytes(a.seal,SEAL,1<<20))
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or seal['revision']!=REVISION:raise ValueError('wrong setup')
    for i in range(6):
        orig,old,high=[np.load(BytesIO(bound_bytes(a.oracle/n,seal['oracle'][n],5<<20)),allow_pickle=False).T
            for n in (f'{k}-{i}.npy' for k in ('original','w4','w6'))]
        if any(x.shape!=(2048,512) or x.dtype!=np.float32 or not np.isfinite(x).all() for x in (orig,old,high)):
            raise ValueError('oracle shape')
        m=np.zeros((3,8));test=np.zeros((8,3,8));upper=np.zeros(8)
        for s,p in enumerate(stripes(a.pack,seal,i,3,crc)):
            sl=slice(s*128,(s+1)*128);scale,neg,k=fields(p[:2],512);w=orig[sl].reshape(-1,128)
            if (decode_stripe(p[:2],512).tobytes()!=old[sl].tobytes() or
                decode_stripe(p,512).tobytes()!=high[sl].tobytes() or not np.array_equal(neg,np.signbit(w))):
                raise ValueError('bad prefix interpretation')
            for mask,dest in [(train,m),(~train,test[s//2])]:
                dest+=moments(k[mask],scale[mask],np.abs(w[mask]),8)
            upper[s//2]+=np.square(w[~train].astype('f8')-high[sl].reshape(-1,128)[~train]).sum()
        tab=fit_table(m,2);tabs.append(tab);scores=np.zeros((8,3))
        for s,p in enumerate(stripes(a.pack,seal,i,2,crc)):
            sl=slice(s*128,(s+1)*128);ref=orig[sl][1::2].astype('f8')
            new=reconstruct(*fields(p,512),tab)[1::2]
            scores[s//2]+=[np.square(ref-y).sum() for y in (old[sl][1::2],new,high[sl][1::2])]
        zs.append(dict(fit=m.tolist(),test=test.tolist(),upper=upper.tolist(),direct=scores.tolist()))
    raw=wire(np.stack(tabs))
    with (a.out/'local.f16').open('xb') as f:f.write(raw)
    save(a.out/'raw.json',dict(seal=SEAL,weights_per_split=3145728,layers=zs,table=sha256(raw).hexdigest(),
        peak=int((cg/'memory.peak').read_text()),events=dict(s.split() for s in (cg/'memory.events').read_text().splitlines())))

def audit(root,pin):
    v=json.loads(bound_bytes(root/'raw.json',pin,65536));tabs=[];scores=[]
    if (len(v['layers'])!=6 or (v['weights_per_split'],v['seal'])!=(3145728,SEAL) or not 0<v['peak']<=1<<30 or
        any(v['events'][k]!='0' for k in ('oom','oom_kill'))):raise ValueError('admission')
    for layer in v['layers']:
        m=np.asarray(layer['fit']);tab=fit_table(m,2);tabs.append(tab)
        stat=np.array([[error(np.asarray(x),geometry(2)[0]),error(np.asarray(x),tab),hi]
                for x,hi in zip(layer['test'],layer['upper'],strict=True)])
        np.testing.assert_allclose(stat,layer['direct'],rtol=1e-10,atol=1e-10);scores.append(layer['direct'])
    if wire(np.stack(tabs))!=bound_bytes(root/'local.f16',v['table'],4096):raise ValueError('fit changed')
    return dict(**screen(scores),table=v['table'],raw=pin)


def gain_screen(root,pin):
    result=audit(root,pin)
    if not result['advance']:raise ValueError('unqualified parent')
    raw=json.loads(bound_bytes(root/'raw.json',pin,65536))
    bounds=[]
    for layer in raw['layers']:
        _,low,high=np.asarray(layer['direct'],'f8').T
        bounds.append(gain_bound(low,high))
    return dict(raw=pin,layers=bounds,possible_any_five_pct=any(b['fraction']>=.05 for b in bounds))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    w=sub.add_parser('worker')
    for k in ('seal','oracle','pack','crc','out'):w.add_argument(k,type=Path)
    for mode in ('audit','gain-screen'):
        r=sub.add_parser(mode);r.add_argument('root',type=Path);r.add_argument('pin')
    a=p.parse_args()
    if a.mode=='worker':worker(a)
    else:print(json.dumps((audit if a.mode=='audit' else gain_screen)(a.root,a.pin),sort_keys=True,allow_nan=False))
