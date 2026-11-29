"""Independently score the six retained GGUF logit files; no CUDA, torch or GGUF decoder."""
import argparse,json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from audit_anchor_allocation import GGUF,SEAL
from harpq.lazy_experts import bound_bytes


def window_losses(z,ids):
    if (z.ndim!=3 or ids.shape!=(z.shape[0],z.shape[1]+1) or z.dtype!=np.float32
            or ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=z.shape[-1]):
        raise ValueError('nonmatching labels/logits')
    values=[]
    for row,targets in zip(z,ids[:,1:]):
        scores=row.astype('f8')
        if not np.isfinite(scores).all():raise ValueError('invalid scores')
        differences=scores-scores[np.arange(len(targets)),targets][:,None]
        values.append(np.logaddexp.reduce(differences,axis=1).mean())
    return np.array(values)


def verify(a,*,panel_seal=SEAL):
    seal=json.loads(bound_bytes(a.root/'panels/seal.json',panel_seal,65536));result={}
    for k in ('replay','wiki','play'):
        base=a.root/'external';summary=json.loads((base/(k+'.json')).read_bytes())
        ids_file=a.old if k=='replay' else a.root/'panels'/(k+'.npy')
        h='8b24d039a9a6a473d0a0fc17f9111ea337e32d21525ba2d1d49357f38667fa95' if k=='replay' else seal[k]['file']
        if sha256_file(ids_file)!=h or summary['panel']!=h:raise ValueError('panel source')
        ids=np.load(ids_file,allow_pickle=False);vs=[]
        for i in range(2):
            dest=base/f'{k}-{i}';half=base/f'{k}-{i}.npy'
            r=json.loads(bound_bytes(dest/'report.json',summary['reports'][i],65536))
            raw=dest/'logits.f32';err=dest/'stderr'
            if (r['gguf']!=GGUF or r['exe']!=summary['executable'] or r['ids']!=sha256_file(half)
                    or sha256_file(raw)!=r['logits'] or sha256_file(err)!=r['stderr']
                    or 'offloaded 33/33 layers to GPU' not in err.read_text()
                    or raw.stat().st_size!=32*64*32000*4):
                raise ValueError('raw conventional evidence')
            token=ids[i*32:i*32+32]
            np.testing.assert_array_equal(token,np.load(half,allow_pickle=False))
            z=np.memmap(raw,mode='r',dtype='<f4',shape=(32,64,32000))
            x=window_losses(z,token);del z
            if not np.allclose(x,r['windows'],rtol=0,atol=1e-11): raise ValueError('half NLL')
            vs.extend(x)
        err=float(np.abs(np.asarray(vs)-summary['windows']).max())
        if err>1e-11:raise ValueError('full panel NLL')
        result[k]=dict(max_window_delta=err,targets=4096,source=sha256_file(base/(k+'.json')))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','old'):p.add_argument(k,type=Path)
    print(json.dumps(verify(p.parse_args()),sort_keys=True,allow_nan=False))
