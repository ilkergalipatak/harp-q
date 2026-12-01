"""Build a separate ordinary HQRA gate pack from authenticated local Mistral weights."""
import argparse
import json
from pathlib import Path
from safetensors import safe_open
from budget_scope import cgroup
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_scale import GATES, pack_matrix
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from qgroup_study import CRC, MANIFEST, write


def build(model, original, crc, out):
    cgroup(4)
    old=json.loads(bound_bytes(original/'manifest.json',MANIFEST,1<<20))
    if (old['format']!='HQRA0001' or old['shards']!={k:list(v) for k,v in SHARDS.items()}
            or GATES!={n for n in old['matrices'] if n.endswith('.gate_proj')} or sha256_file(crc)!=CRC):
        raise ValueError('unexpected input inventory')
    checksum=native_checksum(crc)
    out.mkdir(mode=0o700)
    matrices={}; stats={}
    for file,(size,pin) in SHARDS.items():
        p=model/file
        if p.stat().st_size!=size or sha256_file(p)!=pin: raise ValueError(file)
        with safe_open(p,framework='pt',device='cpu') as shard:
            for n in sorted(GATES):
                if n+'.weight' not in shard.keys(): continue
                t=shard.get_slice(n+'.weight'); meta=old['matrices'][n]
                if (n in matrices or t.get_dtype()!='BF16' or list(t.get_shape())!=[14336,4096]
                        or meta['shape']!=list(t.get_shape())): raise ValueError(n)
                matrices[n],stats[n]=pack_matrix(n,original,meta,lambda row:t[row:row+128].float().numpy(),out,checksum)
                print('sealed gate',len(matrices),n,flush=True)
    if set(matrices)!=GATES: raise ValueError('incomplete gate pack')
    write(out/'weights.json',stats)
    write(out/'manifest.json',dict(format='HQRA0001-gate-scale-v1',original=MANIFEST,
          shards=SHARDS,matrices=matrices,weights=sha256_file(out/'weights.json')))
    print('sealed manifest',sha256_file(out/'manifest.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','original','crc','out'): p.add_argument(key,type=Path)
    build(**vars(p.parse_args()))
