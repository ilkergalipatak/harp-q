"""Attribute the end-to-end *weight read* denominator, not program reads or token latency."""
import json
import os
from pathlib import Path
from audit_joint_anchor import H,read


def audit(root):
    joint=Path(os.environ['JOINT_REF'])
    report=Path(os.environ['JOINT_REPORT'])
    assert H(report)=='ca2be461386c633400b5a44ff7cd6c5304c764a29923f82f1a26dbbc4461f165'
    assert H(root/'report.json')=='f2be50bbfbeb9906854bb7c10ec1b3300d37f41b24ce2254cab63e2d9d614a15'
    panel=read(report);matched=read(root/'report.json');rows=[]
    for i in range(4):
        result={}
        for arm,d in [('stock',joint/f'row.{i}/stock'),('joint',joint/f'row.{i}/joint'),('matched',root/f'row.{i}/matched')]:
            s=[json.loads(l) for l in (d/'steps.jsonl').read_text().splitlines()];r=read(d/'receipt.json')
            assert len(s)==len(r['guests'])==9
            extra=sum(o['read'] for step in s for o in step['ops'])
            if arm=='matched':extra+=sum(o['read'] for step in s for o in step['matched']['reads'])
            gate=sum(step['gates'][0] for step in s)
            common=sum(step['common'][0] for step in s)
            weight=gate+common+extra
            assert weight==sum(a[1] for a in r['guests']) and sum(a[0] for a in r['guests'])>=weight
            target=(matched['rows'][i] if arm=='matched' else panel['rows'][i][arm])['target_read']
            result[arm]=dict(target=target,gate_up=gate,other_common=common+extra-target,weight=weight,
                             process_reads=sum(a[0] for a in r['guests']))
        b=result['stock'];m=result['matched']
        assert b['other_common']==m['other_common'] and b['gate_up']==m['gate_up'] and b['target']-m['target']==b['weight']-m['weight']
        rows.append(dict(paths=result,whole_weight_saving=(b['weight']-m['weight'])/b['weight'],
                         gate_up_fraction=b['gate_up']/b['weight']))
    return dict(rows=rows,includes='nine forwards, aligned serving weight reads; excludes startup/import/diagnostic traffic')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True))
