"""Complete the four-cell paired continuation contrast; not a second candidate gate."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_mc1_phase import OLD, MAP, ARMS, development, fixed_prefix, ledger, read, require, verify_arm
from harpq.fixed_band_evidence import ranks_from_votes
from harpq.lazy_experts import bound_bytes
from harpq.mc1_phase_policy import factorial,require_prompt

PRIMARY='62ac6b59c5d38a38029295049479f8873eaf41ebfbaa8c9c0d6b89d2ba19ab4f'
WORKER='1983b842c7c9541585e470629310236989bf65cf56594909df242339be375538'


def audit(cross,ph,d,lang,pin):
    prior=read(ph/'verified.json',PRIMARY)
    require(not prior['passed'] and development(ph,d,lang,prior['ledger'])==prior)
    saved=ledger(ph/'receipts.sha256',prior['ledger'])
    old={k:read(ph/k/'result.json',saved[k+'/result.json']) for k in ARMS}
    fresh=ledger(cross/'receipts.sha256',pin)
    require(set(fresh)=={'worker.tgz','prompt16/result.json'} and fresh['worker.tgz']==WORKER)
    bound_bytes(cross/'worker.tgz',WORKER,1<<20)
    r=read(cross/'prompt16/result.json',fresh['prompt16/result.json'])
    require('external' not in r and 'chunk' not in r)
    seen={v['scope'] for v in old.values()}
    rev=verify_arm(r,'prompt16',prior['panel'],read(d/'verified.json',OLD),seen,fixed_prefix(lang))
    require_prompt(rev,old['micro']['target_losses'])
    with np.load(BytesIO(bound_bytes(lang/'fit/maps.npz',MAP,2<<20)),allow_pickle=False) as z:
        for j,s in enumerate(z['s']):
            i=str(j);expected=sha256((ranks_from_votes(s)[::8]//8).astype('<u2').tobytes()*3072).hexdigest()
            require(r['phase_hashes'][i][0]==old['micro']['phase_hashes'][i][0] and
                    r['phase_hashes'][i][1]==old['staticmicro']['phase_hashes'][i][1]==expected)
    return dict(prior=PRIMARY,ledger=pin,worker=WORKER,external=False,timing=False,targets=4096,
                suffix_targets=3072,**factorial(old['staticmicro']['target_losses'],old['phase16']['target_losses'],
                                                rev,old['micro']['target_losses']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('cross','primary','down','lang'):p.add_argument(k,type=Path)
    p.add_argument('pin');a=p.parse_args()
    print(json.dumps(audit(a.cross,a.primary,a.down,a.lang,a.pin),sort_keys=True,allow_nan=False))
