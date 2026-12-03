"""Localize charged host memory without opening any new numerical panel row."""
import json
from pathlib import Path
from unittest.mock import patch


class WarmOnlyFinished(Exception):
    pass


def sample(label):
    path = next(x[3:] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    cg = Path('/sys/fs/cgroup')/path.lstrip('/')
    stat = {k:int(v) for k,v in (r.split() for r in (cg/'memory.stat').read_text().splitlines())}
    ev = {k:int(v) for k,v in (r.split() for r in (cg/'memory.events').read_text().splitlines())}
    print(json.dumps(dict(phase=label,scope=cg.name,events=ev,
                          current=int((cg/'memory.current').read_text()),peak=int((cg/'memory.peak').read_text()),
                          memory={k:stat[k] for k in ('anon','file','shmem','kernel','pgmajfault','workingset_refault_file')})),
          file=sink,flush=True)


def run():
    sample('python entry')
    import run_cold_loan
    import run_packed_thin as packed
    sample('imported incumbent')
    original = packed.history
    def warm(e,b,net,state,order,ids,old,**kwargs):
        assert old['warm'] and old['row'] == 4
        sample('warm model built, before first forward')
        verify = kwargs['verify']
        def checked(r,j,ref):
            verify(r,j,ref)  # original independent warm logits/KV and physical bills
            sample('verified warm step '+str(j))
        result = original(e,b,net,state,order,ids,old,**dict(kwargs,verify=checked))
        assert len(result['steps']) == 9
        raise WarmOnlyFinished()
    with patch.object(packed,'history',warm):
        try: run_cold_loan.run(0,'base',False)
        except WarmOnlyFinished: pass
        else: raise ValueError('warm control did not stop before the scored inputs')
    sample('after warm unwound')


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('require assertions')
    with open('warm-phases.jsonl','x') as sink: run()
