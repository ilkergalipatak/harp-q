"""Audit one matched positive-control/clean Nsight pair for the full generation range."""
import argparse
import json
from pathlib import Path
from harpq.integrity import sha256_file
from harpq.streamed_transfers import capture_rows, check_capture


def audit(root):
    rows={}
    for name in ('clean','control'):
        db=root/(name+'.sqlite')
        run=json.loads((root/(name+'-run')/'0-2-zero.json').read_text())
        if run['case']!=[0,'2','zero'] or run['positive_control']!=(name=='control'):
            raise ValueError('wrong control/clean case')
        if name=='clean': baseline=run
        elif (run['tokens'],run['steps'])!=(baseline['tokens'],baseline['steps']):
            raise ValueError('positive control differs in model semantics')
        rows[name]=dict(**check_capture(capture_rows(db),run),sqlite_sha256=sha256_file(db))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args();print(json.dumps(audit(a.root),sort_keys=True))
