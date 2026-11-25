"""Count real liburing queues, check identical numerical work, and mutate an open pack between reads."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from check_native_chunks import fixture,corrupt_chunk


def check(probe):
    with TemporaryDirectory(prefix='harpq-stage-source-') as tmp:
        for case in ('cold','ram','gpu','missing','late-crc','base-crc','mutate','consumer'):
            controls=None
            for reuse in (False,True):
                root=Path(tmp)/(case+str(reuse));_,samples=fixture(root);name='a/İ'
                def op(p,**extra):return dict(matrix=name,prefix=p,**samples[name],**extra)
                if case=='missing':(root/'refine-2.pack').rename(root/'withheld')
                if case=='late-crc':corrupt_chunk(root,name,2,2)
                if case=='base-crc':corrupt_chunk(root,name,0,2)
                ops=[op(p) for p in (1,2,3,4)] if case=='cold' else [op(1),op(4)]
                if case in ('ram','gpu'):ops=[op(1),op(1),op(4)]
                if case=='mutate':ops=[op(4,mutate_after_upload=True,control=False),op(1)]
                if case=='consumer':ops=[op(1,interrupt_compute_after=1,control=False),op(1)]
                req=dict(capacity=8192,gpu_budget=65536 if case=='gpu' else 0,ram_budget=32768 if case=='ram' else 0,
                         compact_ram=case=='ram',reuse_stage_source=reuse,operations=ops)
                res=subprocess.run([probe,root,'--gemv'],input=json.dumps(req),text=True,capture_output=True,check=True)
                rows=json.loads(res.stdout)
                if case in ('mutate','base-crc','consumer'):
                    assert rows[0]['poisoned'] and 'error' in rows[0] and 'poisoned' in rows[1]['error'],rows
                    if case=='mutate':assert rows[0]['total']['ssd_attempts']==2 and rows[0]['total']['physical']==8192
                    if case=='base-crc':assert rows[0]['total']['ssd_attempts']==3 and rows[0]['total']['computed']==2
                    if case=='consumer':assert rows[0]['interrupted_consumers']==1
                    assert rows[0]['total']==rows[1]['total']
                    continue
                observables=[]
                for i,row in enumerate(rows):
                    assert 'error' not in row,row.get('error')
                    p=ops[i]['prefix'];opens=row['opened_queues']
                    expected=(p if case=='cold' or i==0 else {'ram':p-1,'gpu':p-1,'missing':2,'late-crc':3}[case])
                    if not reuse:expected=row['call']['ssd_attempts']
                    assert opens==expected,(case,reuse,p,opens,expected)
                    assert row['peak_queues']==int(opens>0)
                    observables.append([row['result'],row['call'],row['actual_weight_h2d']])
                if reuse:assert observables==controls
                else:controls=observables
            print(case,'passed',flush=True)


if __name__=='__main__':check(Path(sys.argv[1]).resolve())
