"""Prove large groups publish nothing on bad bytes, even in the helper's half."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from check_native_chunks import fixture,ChunkedContainerReader


def check(probe,parallel):
    with TemporaryDirectory(prefix='harpq-auth-group-') as tmp:
        root=Path(tmp)/'pack'
        _,samples=fixture(root,[('w',(512,1024))],cap=65536,stages=2)
        digest=lambda b:hashlib.sha256(b).hexdigest()
        with ChunkedContainerReader(root) as r:
            table=r.build_demand_table(digest((root/'manifest.json').read_bytes()))
            recs={(x.stage,x.metadata['chunk_index']):x for x in r.records}
        (root/'demand.sha256').write_bytes(table)
        assert len(recs)==8 and sum((recs[0,i].length+4095)//4096*4096 for i in range(4))>=128<<10
        def run(ops,cache=False):
            operations=[dict(matrix='w',control=False,**samples['w'],**op) for op in ops]
            req=dict(capacity=65536,reuse_stage_source=True,extent_reads=True,
                     demand_sha256=digest(table),operations=operations)
            if cache:req.update(compact_ram=True,gpu_budget=65536,ram_budget=65536)
            return json.loads(subprocess.run([probe,root,'--gemv'],input=json.dumps(req),text=True,
                                             capture_output=True,check=True).stdout)
        pristine=run([dict(prefix=1),dict(prefix=2)])
        assert [r['parallel_auth_groups'] for r in pristine]==[parallel,3*parallel]
        for stage in (1,0):
            # Last slice is always on the helper; damage padding only (logical CRC still matches).
            rec=recs[stage,3];assert rec.length%4096
            with (root/rec.pack_name).open('r+b') as f:
                f.seek(rec.offset+rec.length);old=f.read(1);f.seek(-1,1);f.write(bytes([old[0]^1]))
            damaged=run([dict(prefix=2),dict(prefix=1)])
            if stage:
                assert damaged[0]['result']['output']==pristine[0]['result']['output']
                assert damaged[0]['result']['prefix']==1 and damaged[0]['call']['wasted_h2d']==0
                assert damaged[1]['result']==pristine[0]['result']
                cached=run([dict(prefix=1),dict(prefix=2),dict(prefix=2)],cache=True)
                for rr in cached[1:]:
                    assert rr['call']['gpu_hits'] and rr['call']['ram_hits'] and rr['call']['wasted_h2d']==0
                    assert rr['result']['output']==cached[0]['result']['output']
                    assert all(entry['stage']==0 for entry in rr['resident']+rr['ram_resident'])
            else:
                assert damaged[0]['poisoned'] and damaged[0]['total']['h2d']==0 and 'poisoned' in damaged[1]['error']
            with (root/rec.pack_name).open('r+b') as f:f.seek(rec.offset+rec.length);f.write(old)
        short=run([dict(prefix=1,read_completions=[4096,0]),dict(prefix=1)])
        assert short[0]['poisoned'] and short[0]['parallel_auth_groups']==0 and short[0]['total']['h2d']==0
        assert 'poisoned' in short[1]['error']
        (root/recs[1,0].pack_name).rename(root/'withheld-residual')
        missing=run([dict(prefix=1),dict(prefix=2)])
        assert missing[1]['result']['prefix']==1 and missing[1]['result']['output']==missing[0]['result']['output']
        assert missing[1]['call']['wasted_physical']==0


if __name__=='__main__':check(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
