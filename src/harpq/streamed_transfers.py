"""Reconcile actual Nsight CUDA activity records with the declared model traffic."""
from collections import Counter
import sqlite3


def capture_rows(path):
    # Read-only URI: never create an empty database when a trace is missing.
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        table='CUPTI_ACTIVITY_KIND_MEMCPY'
        if len(db.execute(f'SELECT DISTINCT deviceId,contextId,globalPid FROM {table}').fetchall())!=1:
            raise ValueError('missing capture or more than one CUDA device/context/process')
        return db.execute(f'SELECT copyKind,bytes,count(*) FROM {table} GROUP BY copyKind,bytes').fetchall()
    finally:
        db.close()


def check_capture(rows,run):
    if run['mode']!='traffic' or not run['independent_profile'] or len(run['tokens'])!=4:
        raise ValueError('not a profiled four-token traffic run')
    counts=Counter()
    for kind,size,calls in rows:
        if kind not in (1,2,8) or min(size,calls)<=0: raise ValueError('unclassified CUDA copy')
        counts[kind,size]+=calls
    h2d=sum(size*n for (k,size),n in counts.items() if k==1)
    status=sum(s['counters']['status_d2h'] for s in run['steps'])
    expected={4:status//4,8:4}
    if run['positive_control']: expected[1024]=1
    if (not status or status%4 or not h2d or h2d!=sum(s['counters']['weight_h2d'] for s in run['steps'])
        or {n:v for (k,n),v in counts.items() if k==2}!=expected):
        raise ValueError('unexplained or missing directional copy')
    return dict(h2d_bytes=h2d,d2h_by_size=expected,d2d_bytes=sum(n*v for (k,n),v in counts.items() if k==8))
