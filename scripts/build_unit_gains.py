"""Generate the frozen identity intervention; requires neither weights nor tokens."""
from pathlib import Path
import argparse
from hashlib import sha256
import numpy as np
from budget_scope import save
from harpq.band_gains import gain_frame
from harpq.learned_bands import MAPS,PACKED,WIDTH

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);a=p.parse_args()
    a.out.mkdir(mode=0o700);z=np.ones(WIDTH,'<f2');pins={}
    for i in range(32):
        name=f'L{i:02d}.gain';raw=gain_frame(i,PACKED,z,z)
        with (a.out/name).open('xb') as f:f.write(raw)
        pins[name]=sha256(raw).hexdigest()
    save(a.out/'manifest.json',dict(format='HQG70001',bank=PACKED,maps=MAPS,fit=None,pages=pins))
