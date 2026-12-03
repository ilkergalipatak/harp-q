"""Match the cgroup's first decision charge on old row 4; do not change the policy."""
import json
import mmap
import os
from pathlib import Path
import sys
from unittest.mock import patch

import measure_elastic_host as model
from headroom_screen import BAND, PAGE, TARGET, pad_bytes


def run(mode):
    assert mode in ('none','adaptive') and os.sysconf('SC_PAGE_SIZE') == PAGE
    allocations = []
    class WithChargeFixture(model.ElasticHost):
        def __init__(self, plan, limit, reserve, m, sample):
            def measured():
                if allocations:
                    return sample()
                before = sample()
                marker = dict(before=before, target=TARGET, band=BAND, mode=mode)
                try:
                    n = pad_bytes(before)
                    region = mmap.mmap(-1,n,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS) if n else None
                    allocations.append(region)  # hold until the ninth forward finishes
                    for off in range(0,n,PAGE):
                        region[off] = 1
                    after = sample()
                    marker.update(after=after, pad=n)
                    if abs(after-TARGET)>BAND:
                        raise ValueError("actual first charge outside the registered band")
                except ValueError as exc:
                    marker.update(admitted=False, reason=str(exc))
                    raise
                else:
                    marker['admitted'] = True
                finally:
                    with open('fixture.json','x') as f: json.dump(marker,f,sort_keys=True)
                return after
            super().__init__(plan,limit,reserve,m,measured)
    with patch.object(model,'ElasticHost',WithChargeFixture):
        model.run(mode)
    actual=json.loads(Path('elastic.json').read_bytes())
    fixture=json.loads(Path('fixture.json').read_bytes())
    assert actual['trace'][0][2]==fixture['after'] and len(allocations)==1


if __name__=='__main__':
    if not __debug__: raise RuntimeError('require assertions')
    run(sys.argv[1])
