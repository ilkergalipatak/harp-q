"""Offline, fail-closed enrollment of fixed trained paired weights; no weight output."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from granite_bundle_stages import INVENTORY
from granite_pair_fixture import sizes
from harpq.granite_frame_seal import certify
from harpq.granite_progressive import name_for,CRC_LIB
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes

BUNDLE='8c18a43af4c07c31bdb12005b68109d3a0707868875ff038c33490b57230454f'


def enroll(index,pack,checksum):
    rows=bound_bytes(index,INVENTORY,600000).decode('ascii').splitlines()
    bundle=json.loads(bound_bytes(pack/'bundle.json',BUNDLE,1<<20))
    if len(rows)!=1536 or bundle['source']!=INVENTORY:raise ValueError('wrong inventory')
    cert=bytearray(b'HQGF0001'+bytes.fromhex(INVENTORY));dims=sizes()
    for l in range(24):
        for e in range(32):
            names=[name_for(l,e,k) for k in ('input','output')];base=2*(32*l+e)
            pins=[row.split() for row in rows[base:base+2]]
            if any(a[0]!=n or len(a)!=5 for n,a in zip(names,pins)):raise ValueError('matrix identity')
            filename=names[0]+'.hqgp1';data=bound_bytes(pack/filename,bundle['files'][filename],2<<20)
            parent=[[bytes(32)]*8 for _ in names];plan=[bytearray(),bytearray()];off=0
            for stage,pair in enumerate(dims):
                for p,n in enumerate(pair):
                    parent[p]=certify(names[p],512 if p else 1024,stage,data[off:off+n],
                                      pins[p][1+stage],parent[p],checksum)
                    plan[p].extend(b''.join(parent[p]));off+=n
            if off!=len(data):raise ValueError('trailing trained bytes')
            cert.extend(plan[0]);cert.extend(plan[1])
    if len(cert)!=40+24*32*2*4*8*32:raise ValueError('incomplete certificate')
    return bytes(cert)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for n in ('index','pack','crc','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    if sha256_file(a.crc)!=CRC_LIB:raise ValueError('wrong CRC library')
    from harpq.mistral_packing import native_checksum
    data=enroll(a.index,a.pack,native_checksum(a.crc))
    with a.out.open('xb') as f:f.write(data)
    pin=sha256(data).hexdigest()
    if sha256_file(a.out)!=pin:raise ValueError('certificate readback mismatch')
    print(len(data),pin)
