"""Export only ranked band IDs; the worker does not mount scores, reference weights or other rows."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from audit_qcompact import archive
from harpq.page_clamp import PINS,pack_bands


def prepare(primary,out):
    for key,(source,expected,_) in PINS.items():
        _,c=archive(primary/f'g4-oracle-{key}'/'teacher.npz',source,64)
        data=pack_bands(c).tobytes()
        if sha256(data).hexdigest()!=expected:raise ValueError("changed frozen page plan")
        with (out/(key+'.bands')).open('xb') as f:f.write(data)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('primary',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();prepare(a.primary,a.out)
