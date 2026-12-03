"""Verify the negative control, full tensor identity, and limits of the native micro-path."""
from hashlib import sha256
import json
from pathlib import Path


def audit(d):
    def H(p):return sha256(p.read_bytes()).hexdigest()
    def load(p):return json.loads(p.read_bytes())
    assert (d/'terminal.status').read_text()=='0\n'
    prep=load(d/'prepare.json')
    assert H(d/'emit.cubin')==prep['cubin'] and H(d/'thin_k_expand.py')==prep['source']
    assert prep['output']=='60d2ba4b398688ac70a78f9cb15279b12e6a09abfc0b10682a991713e646dfc1'
    expected=dict(direct_calls=1,model_read=33030144,h2d=33030144,oracle_d2h=234881024,full_sha256=prep['output'])
    deps=(d/'dependencies.txt').read_text()
    assert 'libcuda.so.1' in deps and all(k not in deps for k in ('libtorch','libtriton','libcublas','libpython','not found'))
    scopes=set();out=[]
    for name in ('rejected','first','second'):
        p=d/name;s=load(p/'scope.json');a,b=s['before'],s['after']
        assert s['status']==(3 if name=='rejected' else 0)
        assert a['scope']==b['scope'] not in scopes and a['limits']==b['limits']==[1472<<20,1536<<20,0]
        scopes.add(a['scope'])
        assert 0<b['peak']<=1536<<20 and all(b['events'][k]==0 for k in ('max','oom','oom_kill','high'))
        rec=dict(name=name,scope=a['scope'],host_peak=b['peak'],scope_sha=H(p/'scope.json'))
        if name=='rejected':
            assert (p/'error.log').read_text().strip()=='input seal rejected before CUDA initialization'
            assert (p/'out.log').stat().st_size==0
        else:
            assert load(p/'result.json')==expected
            samples=[x.split(', ') for x in (p/'board.csv').read_text().splitlines()]
            assert samples and all(u=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8' and n.isdecimal() for u,n in samples)
            peak=max(int(n) for _,n in samples);assert 0<peak<=2560
            rec.update(board=peak,board_sha=H(p/'board.csv'),result_sha=H(p/'result.json'))
        out.append(rec)
    return dict(runs=out,expected=expected,prep=prep,binary_sha=H(d/'expand'),toolchain=(d/'toolchain.txt').read_text().splitlines()[0])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True))
