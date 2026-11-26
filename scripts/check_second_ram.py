"""Exercise interleaved residual hits, prefix-specific credit, rollback and immutable RAM."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from check_native_chunks import corrupt_chunk, fixture, np, progressive_matmul


def run(probe):
    stage=57344
    with tempfile.TemporaryDirectory(prefix='harpq-second-') as tmp:
        for case in ('normal','late-crc','missing','ram-crc','ram-codec'):
            root=Path(tmp)/case;weights,samples=fixture(root,shapes=[('w',(129,513))],cap=16384)
            def op(p,**extra):return dict(matrix='w',prefix=p,**samples['w'],**extra)
            ext=case!='late-crc'
            if case=='normal':ops=[op(1),op(2),op(1,limit=0),op(2,limit=24576),op(3),op(4),{'op':'clear'},op(2)]
            elif case=='late-crc':
                corrupt_chunk(root,'w',1,3);ops=[op(2),op(2)]
            elif case=='missing':
                (root/'refine-1.pack').rename(root/'absent');ops=[op(4),op(4)]
            else:ops=[op(2),op(2,corrupt_chunk=2,corrupt_stage=1,corrupt_ram=case[4:]),op(1)]
            req=dict(compact_ram=True,second_ram=True,extent_reads=ext,reuse_stage_source=ext,
                     gpu_budget=65536,ram_budget=32768,capacity=16384,operations=ops)
            raw=subprocess.check_output([probe,root,'--gemv'],input=json.dumps(req),text=True)
            rows=json.loads(raw)
            if case=='normal':
                assert rows[1]['memory']['ram_occupied']==2*15424,'second packets never admitted'
                for p,r in zip((1,2,1,2,3,4,0,2),rows,strict=True):
                    if p==0:continue
                    assert 'error' not in r,r
                    np.testing.assert_allclose(r['result']['output'],progressive_matmul(
                        np.array(samples['w']['input'],'f4'),weights['w'],prefix=p,
                        bias=np.array(samples['w']['bias'],'f4')),rtol=2e-4,atol=2e-4)
                assert rows[0]['quotes']==[stage*i for i in range(4)] and rows[0]['memory']['ram_occupied']==0
                assert rows[1]['quotes']==[0,24576,24576+stage,24576+2*stage]
                assert rows[2]['charged']==0 and rows[2]['call']['ram_hits']==0
                x=rows[3];assert x['charged']==x['call']['physical']==24576 and x['call']['ssd_attempts']==2
                assert x['call']['ram_hits']==2 and x['actual_weight_h2d']==rows[1]['actual_weight_h2d']
                assert rows[6]['quotes']==[stage*i for i in range(1,5)] and rows[6]['memory']['ram_occupied']==0
                assert rows[7]['call']['physical']==stage*2
            elif case in ('late-crc','missing'):
                for i,r in enumerate(rows):
                    assert not r['poisoned'] and r['result']['prefix']==1 and r['memory']['ram_occupied']==0
                    assert r['quotes']==([0] if case=='missing' else [stage*j for j in range(4)])
                    assert r['call']['ram_hits']==0 and r['result']['stop']==(1 if case=='missing' else 2)
            else:
                bad,after=rows[1:]
                assert bad['poisoned'] and 'error' in bad and 'poisoned' in after['error']
                assert ('cached RAM CRC mismatch' in bad['error'])==(case=='ram-crc')
            print('second-RAM',case,'passed',flush=True)


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
