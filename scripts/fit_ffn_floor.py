"""Offline weight-only fit; seal row ancestry before any text or runtime reads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_rank_budget import MANIFEST,read
from harpq.anchor_packets import read_matrix
from harpq.ffn_floor import NAMES,terms,centroids
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from screen_k_attest import CRC


def run(packs,lib,out):
    if sha256_file(lib)!=CRC:raise ValueError('wrong CRC binary')
    index=read(packs/'manifest.json',MANIFEST)['matrices'];crc=native_checksum(lib);mats={}
    for n in NAMES:
        m=index[n];r,c=m['shape'];fit=np.zeros((2,2),'f8');hashes=[];bill=0
        for row,p,cost in read_matrix(packs,n,m,2,crc):
            if row!=len(hashes)*128 or len(p)!=2:raise ValueError('incomplete W4 teacher')
            fit+=terms(*p,c);hashes.append([sha256(v).hexdigest() for v in p]);bill+=cost
        if len(hashes)*128!=r or bill!=sum(m['size'][:2]):raise ValueError('incomplete training')
        mats[n]=dict(c=centroids(fit),terms=fit.tolist(),hashes=hashes,bytes=bill)
        if n.endswith('down_proj'):print('fit layer',n.split('.')[2],flush=True)
    with out.open('x') as f:json.dump(dict(manifest=MANIFEST,matrices=mats),f,sort_keys=True,allow_nan=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('packs','lib','out'):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.packs,a.lib,a.out)
