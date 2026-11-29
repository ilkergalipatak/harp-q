"""Seal complete input wires and run order from existing frozen panels; reads no outcome files."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from harpq.anchor_confirmation import SEAL
from harpq.anchor_wire import paired_design,encode_request
from harpq.lazy_experts import bound_bytes


def design(panels):
    meta=json.loads(bound_bytes(panels/'seal.json',SEAL,65536))
    data={}
    for key in ('wiki','play'):
        a=np.load(BytesIO(bound_bytes(panels/(key+'.npy'),meta[key]['file'],65536)),allow_pickle=False)
        if a.shape!=(64,65) or a.dtype!=np.int64:raise ValueError('wrong panel')
        data[key]=a
    rows=[]
    for p,g,m,r,i,arms in paired_design():
        wire=encode_request(data[p][r].tolist(),32,m)
        rows.append(dict(panel=p,gib=g,mode=m,row=r,repeat=i,arms=arms,
                         wire_sha256=hashlib.sha256(wire.encode('ascii')).hexdigest()))
    return dict(panel_seal=SEAL,horizon=32,prompt_length=16,gpu_mib=2560,swap=0,
                gpu_cache_mib=512,ram_cache_mib={'2':384,'4':2304},control_layers=14,pairs=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panels',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    with a.out.open('x') as f:json.dump(design(a.panels),f,sort_keys=True,allow_nan=False)
