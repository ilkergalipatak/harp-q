"""GPU integration: exact cold/warm traffic, late corruption, precharge and short completions."""
import json
import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from check_native_chunks import fixture, corrupt_chunk, ChunkedContainerReader


def run(probe):
    with TemporaryDirectory(prefix='harpq-readv-') as tmp:
        for stage in (0,1):
            root=Path(tmp)/f'demand-{stage}'
            _,samples=fixture(root)
            name='a/İ'
            with ChunkedContainerReader(root) as reader:
                rec=next(r for r in reader.records if r.metadata['matrix_id']==name and
                         r.stage==stage and r.metadata['chunk_index']==1)
                table=reader.build_demand_table(hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest())
            (root/'demand.sha256').write_bytes(table)
            with (root/rec.pack_name).open('r+b') as f:
                f.seek(rec.offset+rec.length); f.write(b'!')
            for extent in (False,True):
                ops=[dict(matrix=name,prefix=i,control=False,**samples[name]) for i in (1,2)]
                request=dict(capacity=8192,reuse_stage_source=True,extent_reads=extent,operations=ops,
                             demand_sha256=hashlib.sha256(table).hexdigest())
                cmd=subprocess.run([probe,root,'--gemv'],input=json.dumps(request),text=True,capture_output=True)
                assert cmd.returncode==0,cmd.stderr
                rows=json.loads(cmd.stdout)
                if stage==0:
                    assert rows[0]['poisoned'] and 'poisoned' in rows[1]['error']
                    if extent:assert rows[0]['total']['h2d']==0
                else:
                    assert rows[1]['result']['prefix']==1 and rows[0]['result']['output']==rows[1]['result']['output']
                    if extent:assert rows[1]['call']['wasted_h2d']==0
        for case in ('cold','crc','codec','missing','base','short','retry','budget','exact','cache','mutate'):
            root=Path(tmp)/case
            _,samples=fixture(root)
            name='a/İ'
            def op(prefix,**kw):
                return dict(matrix=name,prefix=prefix,control=False,**samples[name],**kw)
            if case=='crc':corrupt_chunk(root,name,1,2)
            if case=='codec':corrupt_chunk(root,name,1,2,codec=True)
            if case=='missing':(root/'refine-1.pack').rename(root/'unavailable')
            if case=='base':corrupt_chunk(root,name,0,2)
            ops={'cold':[op(i) for i in (1,2,3,4)], 'crc':[op(1),op(4)],
                 'codec':[op(1),op(4)],'missing':[op(1),op(4)],
                 'exact':[op(1,limit=49152)],'cache':[op(1),op(1),op(4)],
                 'base':[op(1),op(1)],'short':[op(1,read_completions=[4096,0]),op(1)],
                 'retry':[op(1),op(1,read_completions=[4096])],
                 'budget':[op(1,limit=32767),op(1)], 'mutate':[op(4,mutate_after_upload=True),op(1)]}[case]
            def collect(ext):
                req=dict(capacity=8192,reuse_stage_source=True,extent_reads=ext,operations=ops)
                if case=='cache':req.update(compact_ram=True,gpu_budget=16384,ram_budget=16384)
                return json.loads(subprocess.run([probe,root,'--gemv'],input=json.dumps(req),text=True,
                                                 capture_output=True,check=True).stdout)
            rows=collect(True)
            if case=='cold':
                ref=collect(False)
                for i,r in enumerate(rows):
                    assert r['readv_calls']==2*(i+1) and r['result']==ref[i]['result'],r
            elif case in ('crc','codec','missing'):
                assert rows[1]['result']['output']==rows[0]['result']['output']
                assert rows[1]['result']['prefix']==1
                assert rows[1]['call']['wasted_physical']==(0 if case=='missing' else 32768)
            elif case=='cache':
                ref=collect(False)
                assert rows[1]['call']['gpu_hits'] and rows[1]['call']['ram_hits']
                assert all(r['result']==s['result'] and r['call']==s['call'] for r,s in zip(rows,ref,strict=True))
            elif case=='exact':
                assert rows[0]['charged']==rows[0]['call']['physical']==49152
            elif case=='retry':
                assert rows[1]['result']==rows[0]['result'] and rows[1]['readv_calls']==3
            else:
                assert rows[0]['poisoned'] and 'poisoned' in rows[1]['error'],rows
                expected={'base':32768,'short':4096,'budget':0,'mutate':32768}[case]
                assert rows[0]['total']['physical']==expected,rows
            print(case,'passed',flush=True)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
