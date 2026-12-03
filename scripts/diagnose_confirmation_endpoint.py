"""One rejected incumbent qualification, with post-forward counters; never a timing cell."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import qualify_cold_endpoint as qualification
try:
    import harpq.host_extents as host
except ModuleNotFoundError as exc:
    if exc.name != 'harpq.host_extents': raise
    import host_extents as host


def numbers(path):
    return {k.rstrip(':'):int(v) for k,v,*_ in (line.split() for line in path.read_text().splitlines())}


def main():
    check = host.validate_host_step
    cg = Path('/sys/fs/cgroup')/next(x[3:] for x in Path('/proc/self/cgroup').read_text().splitlines()
                                    if x.startswith('0::')).lstrip('/')
    old = qualification.load(qualification.CL/'base.0/worker.json')['rows']
    rows = (4,48,49)
    count = 0
    with open('diagnostic.jsonl','x',buffering=1) as out:
        def inspect(r,j,ref):
            nonlocal count
            i, step = divmod(count,9)
            assert step == j and i < 3
            count += 1
            mem = numbers(cg/'memory.stat')
            expect = old[i]['steps'][j]
            same = ('step','common','gates','held','kv_bytes','ram_hits','ram_bytes','ram_entries',
                    'entries','projection_h2d','packed_cache','pipeline')
            v = dict(row=rows[i],step=j,guest=r['guest'],guest_delta=r['guest']-sum(r[k][0] for k in ('common','gates')),
                     reserved=r['reserved'],hash_matches=(r['hashes']==ref),
                     differences={k:[r[k],expect[k]] for k in same if r[k]!=expect[k]},
                     events=numbers(cg/'memory.events'),
                     mem={k:mem[k] for k in ('anon','file','shmem','kernel','pgmajfault','workingset_refault_file')},
                     process_io=numbers(Path('/proc/self/io')))
            try: check(r,j,ref)
            except ValueError:
                print(json.dumps(dict(v,accepted=False)),file=out);raise
            print(json.dumps(dict(v,accepted=True)),file=out)
        with patch.object(host,'validate_host_step',inspect):
            qualification.run(0,'base')
    assert count == 27


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('require assertions')
    main()
