"""Run the real TinyLlama CLI on two prompts, and prepare a receipt for the independent dense replay."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from budget_scope import save
from harpq.integrity import sha256_file


def run(a):
    a.out.mkdir(mode=0o700)
    texts=['The sky is','The sun is'];limit=537788416
    base=[sys.executable,str(Path(__file__).with_name('generate_packed.py')),'--model','tiny','--assets',str(a.tiny),
          '--library',str(a.library),'--extent-reads','--cache-mib','0','256','--compact-ram','--stream',
          '--max-new-tokens','4','--aligned-read-budget-bytes',str(limit),'--eligible-prefixes','2','3']
    tokens=[];steps=None
    for i,pin in enumerate(['0'*64,a.pin,a.pin]):
        d=a.out/str(i);d.mkdir()
        with (d/'stdout').open('x') as stdout,(d/'stderr').open('x') as stderr:
            rc=subprocess.run(base+['--prompt',texts[max(0,i-1)],'--trusted-demand-sha256',pin],
                              env=dict(os.environ,HF_HUB_OFFLINE='1'),stdout=stdout,stderr=stderr,timeout=180).returncode
        rows=[json.loads(x) for x in (d/'stdout').read_text().splitlines()]
        if i==0:
            if rc==0 or rows or 'demand table SHA-256 mismatch' not in (d/'stderr').read_text():
                raise ValueError('incorrect external pin did not fail before first token')
            continue
        if rc:raise ValueError('CLI failed; inspect '+str(d/'stderr'))
        r=rows[-1]['result'];token=[v['id'] for v in rows[:-1]];s=r['read_steps']
        if (len(token)!=4 or token!=r['token_ids'] or r['opening']!='demand' or r['trusted_demand_sha256']!=pin
                or r['direct_source']!='extent' or r['model']!='tiny' or [v['prefix'] for v in s]!=[2,3,3,3]
                or any(v['charged']!=limit or v['completed']!=limit or v['fallback_projections'] for v in s)
                or (steps is not None and steps!=s)):raise ValueError('unexpected CLI history')
        tokens.append(token);steps=s
    save(a.out/'report.json',dict(tokens=tokens,steps=steps,library=sha256_file(a.library),limit=limit,table=a.pin))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tiny','library','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--pin',required=True)
    run(p.parse_args())
