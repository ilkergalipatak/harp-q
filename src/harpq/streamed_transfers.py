"""Reconcile actual Nsight CUDA activity records with the declared model traffic."""
from collections import Counter
import hashlib
import heapq
import sqlite3
import struct


def h2d_geometry(rows):
    """CPU API-entry to GPU-completion occupancy (not hardware queue depth)."""
    live=[];ends=[];seen=set();streams={};profile={};depth=Counter()
    order=hashlib.sha256();last=-1;total=active=0
    for entered,start,end,size,stream,corr in rows:
        if (any(type(x) is not int or x<0 for x in (entered,start,end,size,stream,corr))
                or entered<last or not entered<=start<end or not 0<size<1<<63 or corr in seen):
            raise ValueError('invalid or duplicate CUDA copy/host correlation')
        seen.add(corr);last=entered
        while live and live[0]<=entered:heapq.heappop(live)
        heapq.heappush(live,end);depth[len(live)]+=1
        # Numeric stream handles may change from process to process.
        sid=streams.setdefault(stream,len(streams))
        order.update(struct.pack('<QQ',sid,size))
        by=profile.setdefault(size,dict(copies=0,active_ns=0))
        by['copies']+=1;by['active_ns']+=end-start
        total+=size;active+=end-start;ends.append((start,end))
    if not seen:raise ValueError('no H2D records')
    union=0;upto=0
    for start,end in sorted(ends):
        union+=max(0,end-max(start,upto));upto=max(upto,end)
    return dict(count=len(seen),bytes=total,active_ns=active,union_ns=union,streams=len(streams),
                outstanding_at_entry=dict(depth),by_size=profile,order_sha256=order.hexdigest())


def serial_copy_sizes(rows,reference):
    """A single synchronized stream is a valid control only for serial H2D intake."""
    result=h2d_geometry(rows)
    if (result!=reference or result['streams']!=1 or result['union_ns']!=result['active_ns']
            or result['outstanding_at_entry']!={1:result['count']}):
        raise ValueError('not the original single-stream, one-outstanding H2D order')
    return [row[3] for row in rows]


def copy_rate_gate(runtime,controls):
    """Equal volumes: runtime rate / isolated rate = isolated time / runtime time."""
    if len(controls)!=3:raise ValueError('expected exactly three independent controls')
    keys=('count','bytes','order_sha256','streams','outstanding_at_entry')
    if any(any(c[k]!=runtime[k] for k in keys) or c['union_ns']!=c['active_ns']
           for c in [runtime,*controls]) or runtime['streams']!=1 or runtime['active_ns']<=0:
        raise ValueError('non-identical H2D workloads')
    tests=[5*c['active_ns']>=4*runtime['active_ns'] for c in controls]
    return dict(ratios=[c['active_ns']/runtime['active_ns'] for c in controls],meets_80pct=tests,
                all_meet=all(tests))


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
