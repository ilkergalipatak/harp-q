"""Verify a compact, SHA-bound WSL quality report outside the GPU host."""
import argparse
import json
from pathlib import Path
from harpq.lazy_experts import bound_bytes
from harpq.mistral_transfer import INPUTS,SCREEN,check_published_bounds


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);p.add_argument('sha256')
    a=p.parse_args();v=json.loads(bound_bytes(a.report,a.sha256,32768))
    if (v['screen'],v['inputs'],v['quality_only'],v['page_lists_validated'],v['q4_repeats'])!=(SCREEN,INPUTS,True,262144,2):
        raise ValueError('wrong screen or incomplete evidence')
    check_published_bounds(v)
    print(json.dumps({k:v[k] for k in ('documents','paired_decode_targets','original','q4','advance')},sort_keys=True))
