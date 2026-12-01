"""Use actual encoder visits; never turn an offline projection into measured I/O."""
import argparse
import json
from pathlib import Path
from audit_marian_bands import read,require
from audit_marian_translation_clock import QUALIFIED
from harpq.marian_encoder_host import screen
from harpq.marian_encoder_stream import shapes,layout


def audit(qualified):
    q=read(qualified/'verified.json',QUALIFIED);a=q['arms']['stream']
    w=read(qualified/'stream.json',a['pin']);_,payload,frame=layout(shapes())
    flows=w['flows']
    require(q['advance'] and len(flows)==256 and all(not r['decode'] for r in flows),'wrong parent')
    result=screen([r['encode'] for r in flows],frame,payload)
    require([result['zero']['file'],result['zero']['h2d']]==a['encoder_file_h2d'],'parent not reproduced')
    return dict(qualified=QUALIFIED,sources=len(flows),scope='after setup; encoder only; modeled',**result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('qualified',type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True))
