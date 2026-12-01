"""Derive the pinned native catalog without reopening or rewriting any weight file."""
import argparse
from pathlib import Path
from audit_granite_compact_pair import INDEX
from audit_marian_bands import read,require
from harpq.granite_compact_native import record_bytes
from harpq.integrity import sha256_file


def export(path,out):
    idx=read(path,INDEX);require(idx['codec']=='HQGC0001' and len(idx['records'])==768,'bad compact index')
    with out.open('xb') as f:
        f.write(b'HQGI0001'+bytes.fromhex(INDEX))
        for l in range(24):
            for e in range(32):f.write(record_bytes(l,e,idx['records'][f'l{l:02}_e{e:02}']))
    return sha256_file(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('index',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();print(export(a.index,a.out))
