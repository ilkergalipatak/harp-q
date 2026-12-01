"""Admission under a real caching allocator limit, not whole-device VRAM."""
from hashlib import sha256
import json


def cap_schedule(i):
    if type(i)!=int or i not in range(4):raise ValueError('unexpected capacity period')
    return [('resident',336),('stream',336),('stream',448),('resident',448)][i]


def fingerprint(row):
    return sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def validate_admission(w,cap,n,total):
    if (w['backend']!='native' or w['limit']!=cap or w['probe']!=[1<<20,cap+(1<<20),1<<20]
            or w['outcomes']!=['ok','oom','ok'] or w['probe_ooms']!=1
            or not 3<<30<w['free_before']<=w['total'] or not 1<<30<w['free_after']<=w['total']
            or not 0<w['peak']<=w['reserved']<=cap or not 0<=n<=total):
        raise ValueError('invalid allocator witness or peak')
    if n==total:
        if w['error'] is not None or w['at']!='complete' or w['run_ooms']!=0:raise ValueError('false completion')
    elif (w['error'] not in ('OutOfMemoryError','CUDAOutOfMemoryError') or w['at'] not in ('setup','source','decode')
          or w['run_ooms']!=1 or (w['at']=='setup' and n!=0)):
        raise ValueError('not an evidenced model allocation denial')


def capacity_claim(completed):
    return completed==[False,True,True,True]
