"""Registration only. Do not score any row or launch a candidate in this command."""
import json
import os
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file as H
from harpq.conditional_up import CAL_INPUT
from prefill_confirmation import freeze


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    parent=Path('report.json');p=Path(os.environ['I'])
    assert H(p)==CAL_INPUT and p.stat().st_size==64*64*8
    v=json.loads(parent.read_bytes());a=v['comparisons']['base']
    assert not a['pass'] and a['wins']==8 and a['request_pct'] < -5 and a['p95_pct']>0 and v['comparisons']['serial']['pass']
    assert not Path('external').exists()
    plan=freeze(np.fromfile(p,'<i8').reshape(64,64))
    print(json.dumps(dict(parent=H(parent),bank=CAL_INPUT,**plan),sort_keys=True))
