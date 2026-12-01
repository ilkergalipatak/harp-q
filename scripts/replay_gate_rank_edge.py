"""Reproduce the descriptive rank-of-substituted-band histogram on the three natural tapes."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.gate_route_cross import ROSTER
from harpq.lazy_experts import bound_bytes


def check(root,hist_pin):
    hashes=json.loads(bound_bytes(root/'routes.json',ROSTER,8192))
    expected=json.loads(bound_bytes(root/'rank-loss-histogram.json',hist_pin,8192))
    for arm in ('original','anchor'):
        bins=np.zeros((2,2,59),'i8')
        for layer in range(32):
            def fetch(k):
                pin=hashes[k][layer]
                raw=bound_bytes(root/f'{k}-{k}/tapes/layer-{layer}.bin',pin,483328)
                return np.frombuffer(raw,'<u2').reshape(64,64,59)
            old,new=fetch(arm),fetch('table')
            # Binary search in disjoint per-position address ranges, independently
            # of the initial scatter/gather histogram. Ranking matters for the bins.
            for side,(x,y) in enumerate(((old,new),(new,old))):
                offset=(448*np.arange(4096)).reshape(64,64,1)
                targets=x+offset;bank=(np.sort(y,axis=2)+offset).ravel()
                idx=np.minimum(np.searchsorted(bank,targets),len(bank)-1)
                absent=bank[idx]!=targets
                bins[side,0]+=absent[:,:16].sum((0,1))
                bins[side,1]+=absent[:,16:].sum((0,1))
        if bins.tolist()!=expected[arm]:raise ValueError('rank evidence mismatch')
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('pin')
    args=p.parse_args();print(check(args.root,args.pin))
