"""Export only an A-fitted membership map and 22 C token IDs, never the replay schedule."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.split_purchase import INPUT_C
from sweep_v4_reuse import SCHEDULE

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('plan','ids','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    if sha256_file(a.plan)!=SCHEDULE or sha256_file(a.ids)!=INPUT_C:raise ValueError('wrong frozen sources')
    with np.load(a.plan,allow_pickle=False) as f:
        x=f['hot8'].tobytes()
    for name,data,pin in [('hot.bool',x,'38afe58eef9b7b3519727e4a0eefa6774f4a9768adb9dd6b9852492ab71cafc1'),
        ('ids.i64',a.ids.read_bytes()[:176],'359cf95b9cea9fc7a1062d5a122177a1e7e8dcabf933498acaefa49bf8caaf8f')]:
        if sha256(data).hexdigest()!=pin:raise ValueError('wrong live input')
        with (a.out/('reuse-'+name)).open('xb') as f:f.write(data)
