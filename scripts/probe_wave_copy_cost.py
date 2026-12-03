"""Single-thread anonymous-RAM diagnostic, not a model benchmark."""
from contextlib import ExitStack
import json
import mmap
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from wave_copy_probe import materializations


KNOBS=('MALLOC_MMAP_THRESHOLD_','MALLOC_TRIM_THRESHOLD_')
ORDER=((0,0),(1,1),(0,1),(1,0),(1,0),(0,1),(1,1),(0,0))


def guest():
    return int(next(l.split(':')[1] for l in Path('/proc/self/io').read_text().splitlines() if l.startswith('read_bytes:')))


def cell(full):
    assert sys.platform=='linux';cpu=min(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpu})
    seq=materializations(full);records=[]
    with ExitStack() as ctx:
        buf={n:ctx.enter_context(mmap.mmap(-1,n)) for n in set(seq)}
        for b in buf.values():
            for i in range(0,len(b),4096):b[i]=93
            b[-1]=71
        for rep in range(5):
            before=guest();r0=resource.getrusage(resource.RUSAGE_SELF);a=perf_counter_ns()
            for n in seq:
                v=bytearray(buf[n])
                if len(v)!=n or v[0]!=93 or v[-1]!=71:raise ValueError('bad owned copy')
                del v
            dt=perf_counter_ns()-a;r1=resource.getrusage(resource.RUSAGE_SELF);read=guest()-before
            assert dt>0 and (not rep or (read==0 and r1.ru_majflt==r0.ru_majflt))
            records.append(dict(ns=dt,minflt=r1.ru_minflt-r0.ru_minflt,majflt=r1.ru_majflt-r0.ru_majflt,read=read))
    return dict(cpu=cpu,bytes=sum(seq),calls=len(seq),allocator=[os.getenv(k) for k in KNOBS],records=records)


def panel():
    # Do not run concurrently with the single-GPU comparison.
    assert Path('external/report.json').stat().st_size>0
    rows=[];cpus=set()
    for fixed,full in ORDER:
        env=dict(os.environ)
        for k in (*KNOBS,'MALLOC_ARENA_MAX','GLIBC_TUNABLES'):env.pop(k,None)
        if fixed:env.update(dict.fromkeys(KNOBS,'131072'))
        v=json.loads(subprocess.check_output([sys.executable,__file__,'cell',str(full)],env=env))
        assert v['allocator']==(['131072']*2 if fixed else [None]*2)
        cpus.add(v['cpu']);rows.append([fixed,full,v])
    assert len(cpus)==1
    summary={}
    for fixed,full in set(ORDER):
        processes=[v for f,t,v in rows if (f,t)==(fixed,full)];assert len(processes)==2
        summary[f'{fixed}.{full}']=[dict(ms=median(r['ns']/1e6 for r in v['records'][1:]),
            minflt=median(r['minflt'] for r in v['records'][1:])) for v in processes]
    return dict(rows=rows,summary=summary)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    if sys.argv[1:]==['panel']:v=panel()
    elif sys.argv[1:] in (['cell','0'],['cell','1']):v=cell(sys.argv[2]=='1')
    else:raise ValueError('panel or cell 0/1 expected')
    print(json.dumps(v,sort_keys=True,allow_nan=False))
