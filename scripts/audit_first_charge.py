"""Rebuild signed nonoverlapping charge deltas for the two observed executions."""
from hashlib import sha256
import json
from pathlib import Path
from first_charge import delta
from first_charge_audit import check_read


def audit(root):
    def load(p):return json.loads(p.read_bytes())
    def H(p):return sha256(p.read_bytes()).hexdigest()
    assert (root/'terminal.status').read_text()=='0\n'
    scopes=set(); runs=[]; shared=None
    for arm in ('first','second'):
        p=root/arm
        s=load(p/'scope.json'); a,b=s['before'],s['after']
        assert s['status']==0 and a['scope']==b['scope'] not in scopes
        scopes.add(a['scope'])
        assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and b['peak']<=b['limits'][1]
        assert all(not b['events'][k] for k in ('max','oom','oom_kill'))
        assert not (p/'elastic.json').exists() and (p/'scores.f32').stat().st_size==0
        board=[x.split(', ') for x in (p/'board.csv').read_text().splitlines()]
        assert board and all(u=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8' and n.isdecimal() for u,n in board)
        peak=max(int(n) for _,n in board); assert 0<peak<=2560
        rows=[json.loads(line) for line in (p/'phases.jsonl').read_text().splitlines()]
        assert all(r['scope']==a['scope'] for r in rows)
        events=[r['phase'] for r in rows]
        assert len(events)==len(set(events)) and all(
            r['phase'] in ('loaded-torch','loaded-transformers','loaded-triton')
            for r in rows[1:events.index('imports')])
        assert [e for e in events if not e.startswith('loaded-')]==[
            'entry','imports','before-skeleton','after-skeleton','model-setup','prefill','layer0','before-extent','after-extent']
        assert all(r['current']>0 and r['anon']>=0 and r['file']>=r['shmem'] and r['kernel']>=0
                   and sum(r['smaps'].values())>0 and r['smaps'].get('weights',0)==0 for r in rows)
        assert all(x['read_bytes']<=y['read_bytes'] and x['high']<=y['high'] for x,y in zip(rows,rows[1:]))
        assert b['events']['high']>=rows[-1]['high']
        by={r['phase']:r for r in rows}
        for label in ('model-setup','prefill','layer0','before-extent','after-extent'):
            m=by[label]['model'];assert m['ram']==0 and 0<=m['common_resident']<=107520000 and m['common_resident']%4096==0
            if m['parent_resident'] is None:assert label=='model-setup'
            else:assert all(0<=n<=cap and n%4096==0 for n,cap in zip(m['parent_resident'],[2621440,1114112]*2,strict=True))
        assert by['prefill']['model']['common']==by['model-setup']['model']['common']==[67,182312960]
        assert by['prefill']['model']['gpu']==0 and by['prefill']['model']['gate']==[0,0]
        pre,end=rows[-2:]
        assert pre['extent']==end['extent']==33030144
        check_read(pre['model'],end['model'])
        ledger=[(r['phase'],{k:r['model'][k] for k in ('common','gate','gpu','ram')}) for r in rows if r['model']]
        if shared is None:shared=ledger
        else:assert shared==ledger
        runs.append(dict(scope=a['scope'],board=peak,host_peak=b['peak'],high=b['events']['high'],phases=events,
                         adjacent=[delta(x,y) for x,y in zip(rows,rows[1:])],
                         endpoint={k:end[k] for k in ('current','anon','file','kernel','shmem','proc','smaps','read_bytes','model')},
                         pins={k:H(p/k) for k in ('board.csv','scope.json','phases.jsonl','scores.f32')}))
    assert runs[0]['phases']==runs[1]['phases']
    return dict(runs=runs,endpoint_difference_second_minus_first=delta(runs[0]['endpoint'],runs[1]['endpoint']))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True))
