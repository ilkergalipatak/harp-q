"""Preserve the exact failed step without changing the original validation or accounting."""
import json
import os
from pathlib import Path
from unittest.mock import patch
try:import harpq.host_extents as host
except ModuleNotFoundError as exc:
    if exc.name!='harpq.host_extents':raise
    import host_extents as host
import observe_exchange_addresses as obs
from run_rolling_ticket import run


def main():
    reference=Path(os.environ['DL'])/'early.0/worker.json'
    archive=json.loads(reference.read_bytes())['rows'];count=0;check=host.validate_host_step
    def validate(r,j,expected):
        nonlocal count
        ix,step=divmod(count,9);assert step==j;count+=1
        try:check(r,j,expected)
        except ValueError:
            old=archive[ix]['steps'][j]
            fields=('step','common','gates','guest','held','reserved','kv_bytes','hashes','projection_h2d')
            v={k:[old[k],r[k]] for k in fields if old[k]!=r[k]}
            with open('failed-step.json','x') as f:
                json.dump(dict(row=archive[ix]['row'],step=j,differences=v,
                     actual_guest=r['guest'],expected_bill=r['gates'][0]+r['common'][0]),f,sort_keys=True)
            raise
    with patch.object(host,'validate_host_step',validate),patch.object(obs,'run',lambda b,_:run(b,'serial',True)):
        obs.observe(0)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main()
