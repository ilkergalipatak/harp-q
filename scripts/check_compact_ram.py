"""Real CUDA compact-RAM admission, accounting, immutability checks and stage rollback."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from check_native_chunks import fixture, corrupt_chunk, progressive_matmul, np


def run(probe):
    name='a/İ'
    with tempfile.TemporaryDirectory(prefix='harpq-compact-') as tmp:
        for case in ('normal','missing','late-crc','base-crc','ram-crc','ram-codec','file-change'):
            root=Path(tmp)/case;weights,samples=fixture(root)
            if case=='missing':(root/'refine-2.pack').rename(root/'withheld')
            if case in ('late-crc','base-crc'):corrupt_chunk(root,name,2 if case=='late-crc' else 0,2)
            def op(p,**extra):return dict(matrix=name,prefix=p,**samples[name],**extra)
            if case=='normal':ops=[op(i) for i in (1,2,3,4)]+[{'op':'clear'},op(1)]
            elif case.startswith('ram-'):ops=[op(1),op(2,corrupt_chunk=4,corrupt_ram=case[4:]),op(1)]
            elif case=='file-change':ops=[op(1),op(1,mutate_before=True),op(1)]
            elif case=='base-crc':ops=[op(1),op(1)]
            else:ops=[op(1),op(4)]
            proc=subprocess.run([probe,root,'--gemv'],input=json.dumps(dict(capacity=8192,
                gpu_budget=0,ram_budget=32768,compact_ram=True,operations=ops)),text=True,capture_output=True,check=True)
            rows=json.loads(proc.stdout)
            if case=='normal':
                for p,row in zip((1,2,3,4,0,1),rows,strict=True):
                    if p==0:
                        assert row['clear'] and row['memory']['ram_occupied']==0 and row['memory']['ram_peak']==31104
                        continue
                    assert 'error' not in row, row.get('error')
                    np.testing.assert_allclose(row['result']['output'],progressive_matmul(np.array(samples[name]['input'],'f4'),
                        weights[name],prefix=p,bias=np.array(samples[name]['bias'],'f4')),atol=2e-4,rtol=2e-4)
                    assert row['memory']['ram_occupied']==31104 and row['call']['ram_hits']==(6 if p>1 else 0)
                    assert row['call']['gpu_hits']==0 and row['ram_call']['evictions']==0
            elif case in ('missing','late-crc'):
                r=rows[-1]
                assert r['result']['prefix']==2 and r['result']['stop']==(1 if case=='missing' else 2) and not r['poisoned']
                assert r['call']['ram_hits']==6 and r['call']['discarded']==(0 if case=='missing' else 2)
                np.testing.assert_allclose(r['result']['output'],progressive_matmul(np.array(samples[name]['input'],'f4'),
                    weights[name],prefix=2,bias=np.array(samples[name]['bias'],'f4')),atol=2e-4,rtol=2e-4)
            else:
                bad,after=rows[-2:]
                assert bad['poisoned'] and 'error' in bad and 'poisoned' in after['error'] and bad['total']==after['total']
                if case=='ram-crc':assert 'cached RAM CRC mismatch' in bad['error']
                if case=='ram-codec':assert 'CRC' not in bad['error']
            print(case,'passed',flush=True)


if __name__=='__main__':
    from check_second_ram import run as second
    probe=Path(sys.argv[1]).resolve();run(probe);second(probe)
