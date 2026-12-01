"""Read two real down matrices through O_DIRECT; missing stages exist only in private views."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from harpq.anchor_packets import length,read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_reader import CellReader
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_packing import native_checksum
from audit_mistral_down_cells import require
from screen_k_attest import CRC


def check(pack,scratch,lib):
    pin='3a5d5ba9f8701b33a0b59f5533edcf98b478d33354818a5581914e34371f7143'
    mats=json.loads(bound_bytes(pack/'manifest.json',pin,65536))['matrices']
    require(sha256_file(lib)==CRC);crc=native_checksum(lib);result={}
    for i in (0,1):
        n=f'model.layers.{i}.mlp.down_proj';wire=wire_name(n);m=mats[n];r,c=m['shape'];digests=[sha256() for _ in range(4)]
        for _,parts,_ in read_matrix(pack,wire,m,4,crc):
            require(len(parts)==4)
            for h,part in zip(digests,parts,strict=True):h.update(part)
        results=[]
        for have in (0,1,2,3,4):
            with TemporaryDirectory(dir=scratch,prefix='down-cold-view-') as temp:
                root=Path(temp)
                for j in range(4):
                    if j<have:os.link(pack/f'{wire}.{j}',root/f'{wire}.{j}')
                    elif j>have:(root/f'{wire}.{j}').touch(exist_ok=False)  # invalid if wrongly consumed
                reader=CellReader(root,{n:m},direct=True,checksum=crc);out=np.empty(reader.max_payload,'u1')
                try:
                    if have==0:
                        try:reader.load(n,4,out)
                        except FileNotFoundError:continue
                        raise ValueError('base absence was not rejected')
                    used,bill,payload=reader.load(n,4,out)
                    offset=0
                    for j in range(have):
                        size=r//128*length(c,j)
                        require(sha256(out[offset:offset+size]).digest()==digests[j].digest());offset+=size
                    require((used,bill,payload)==(have,sum(m['size'][:have]),offset))
                    results.append([used,bill,payload])
                finally:reader.close()
        result[n]=dict(prefixes=results,base_absence_rejected=True,stage_payload_sha=[h.hexdigest() for h in digests])
    return dict(pack=pin,layers=result,direct=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pack','scratch','lib'):p.add_argument(k,type=Path)
    print(json.dumps(check(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
