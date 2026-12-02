"""Write physical joint-band extents. Preserve all four original aligned frames."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from audit_rank_budget import read
from budget_scope import cgroup,save
from harpq.channel_bands import BANDS,LEAF
from harpq.integrity import sha256_file
from harpq.w4_activation import CATALOG


def run(a):
    cg=cgroup(4);v=read(a.fit/'manifest.json',CATALOG)['matrices']
    b=read(a.bands/'catalog.json',BANDS,2<<20)['matrices'];layers={}
    for i in range(32):
        prefix=f'model.layers.{i}.mlp';n=prefix+'.up_proj';d=prefix+'.down_proj';layers[str(i)]=[]
        with ExitStack() as st:
            dest=st.enter_context((a.out/f'L{i:02d}.joint').open('xb'));us=sha256()
            fs=[st.enter_context(p.open('rb')) for p in [a.fit/'diag'/(n+'.t1'),*(a.bands/(d+'.t'+str(j)) for j in (1,2,3))]]
            for k in range(112):
                parts=[f.read(LEAF) for f in fs];us.update(parts[0]);pins=[sha256(z).hexdigest() for z in parts]
                if any(len(z)!=LEAF for z in parts) or pins[1:]!=[b[d]['t'+str(j)][k] for j in (1,2,3)]:
                    raise ValueError('wrong down frames or truncated input')
                blob=b''.join(parts);dest.write(blob);layers[str(i)].append([sha256(blob).hexdigest(),*pins])
            if any(f.read(1) for f in fs) or us.hexdigest()!=v[n]['sha']['diag']:raise ValueError('wrong up source')
    save(a.out/'catalog.json',dict(format='HQCB-JOINT1',fit=CATALOG,down=BANDS,layers=layers))
    save(a.out/'result.json',dict(catalog=sha256_file(a.out/'catalog.json'),scope=cg.name,
        host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fit','bands','out'):p.add_argument(n,type=Path)
    run(p.parse_args())
