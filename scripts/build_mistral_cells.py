"""Build a single registered projection family from both authenticated shards."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from safetensors import safe_open
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_pack import pack_matrix,projection_scope
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import SHARDS
from qgroup_study import CRC,MANIFEST,write


def build(model,original,crc,out,role='up'):
    if sha256_file(crc)!=CRC:raise ValueError('wrong CRC library')
    checksum=native_checksum(crc)
    old=json.loads(bound_bytes(original/'manifest.json',MANIFEST,1<<20))
    names,shape=projection_scope(role)
    if (old['format']!='HQRA0001' or old['shards']!={k:list(v) for k,v in SHARDS.items()}
            or {n for n in old['matrices'] if n.endswith('.'+role+'_proj')}!=names):raise ValueError('original inventory')
    out.mkdir(mode=0o700);index={}
    with ExitStack() as opened:
        for f,(size,pin) in SHARDS.items():
            path=model/f
            if path.stat().st_size!=size or sha256_file(path)!=pin:raise ValueError(f)
            shard=opened.enter_context(safe_open(path,framework='pt',device='cpu'))
            for n in sorted(names):
                if n+'.weight' not in shard.keys():continue
                t=shard.get_slice(n+'.weight')
                if n in index or list(t.get_shape())!=shape or old['matrices'][n]['shape']!=shape:
                    raise ValueError('original projection geometry')
                index[n]=pack_matrix(n,original,old['matrices'][n],lambda row:t[row:row+128].float().numpy(),
                                     out,checksum)
                print('sealed',len(index),n,flush=True)
    if set(index)!=names:raise ValueError('incomplete projection pack')
    write(out/'manifest.json',dict(format='MC1',original=MANIFEST,shards=SHARDS,matrices=index))
    print('manifest',sha256_file(out/'manifest.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','original','crc','out'):p.add_argument(key,type=Path)
    p.add_argument('--role',choices=('up','down'),default='up')
    build(**vars(p.parse_args()))
