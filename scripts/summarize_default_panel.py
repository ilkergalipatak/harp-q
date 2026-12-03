"""Input-level sensitivity and exact numerical identity, without opening another quality set."""
import json
import os
from pathlib import Path
from analyze_loan_phases import table
from audit_down_loan import H,load
from ticket_sensitivity import summarize


def analyze(root,fr):
    assert H(fr/'report.json')=='6c574383163696d4fe6bd11a4c86f415665a42f7174ecce328dae1f19a6be86a'
    archive=load(fr/'report.json');internal=load(root/'report.json');pins=archive['pins']
    def times(v,arm):return {k:q[0] for k,q in table(v,arm).items()}
    result=dict(parent=H(root/'report.json'),quality_source=H(fr/'report.json'))
    for name in ('base','serial'):
        result['early-'+name]=summarize(times(internal,'early.'),times(internal,name+'.'))
    for tag,c in internal['cells'].items():
        b=tag.split('.')[1];p=root/tag/'scores.f32'
        assert H(p)==c['pins'][p.name]==pins[f'h.2.{b}/scores.f32']
    if all(v['pass'] for v in internal['comparisons'].values()):
        d=root/'external';ext=load(d/'report.json')
        assert ext['parent']==result['parent']
        for tag,c in ext['cells'].items():
            if tag.startswith('q'):name='raw.f32';key=f'q.0.{tag[1:]}/{name}'
            else:name='scores.f32';key=f'h.2.{tag[1:]}/{name}'
            assert H(d/tag/name)==c['pins'][name]==pins[key]
        result['external']=summarize(times(ext,'a'),times(ext,'q'))
        result['external_report']=H(d/'report.json')
    result['archived_quality']=archive['quality']
    return result


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(analyze(Path.cwd(),Path(os.environ['FR'])),sort_keys=True,allow_nan=False))
