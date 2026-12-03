"""Post-decision tail attribution; never reopen the native gate from this analysis."""
import json
import math
import os
from pathlib import Path
from audit_down_loan import H,load
from analyze_loan_phases import table
from decode_tail_context import compare


def analyze(root,pc):
    internal=load(root/'report.json');v=internal['comparisons']['base']
    assert not v['pass'] and v['request_pct'] < -5 and v['wins']>=6 and v['p95_pct']>0
    assert internal['comparisons']['serial']['pass'] and not (root/'external').exists()
    assert H(pc/'report.json')=='2a4d5317446ccd1ecfc46bd931c31e44931cbe783a0c3a0cc7b84ebca1dff560'
    assert H(pc/'external/report.json')=='915c7c87ba1b61cbf7f93bbd65126b2a3c40fe51e1efa4e5cefb6d54653455c5'
    def rows(r,prefix):return {i:d for i,(_,d) in table(r,prefix).items()}
    study=compare(rows(internal,'early.'),rows(internal,'base.'))
    assert math.isclose(study['candidate']['ms'],internal['metrics']['early']['decode_ms'][1])
    assert math.isclose(study['reference']['ms'],internal['metrics']['base']['decode_ms'][1])
    prior=compare(rows(load(pc/'external/report.json'),'a'),rows(load(pc/'report.json'),'early.'))
    return dict(report=H(root/'report.json'),current=study,prior_repeat_of_incumbent=prior)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(analyze(Path.cwd(),Path(os.environ['PC'])),sort_keys=True,allow_nan=False))
