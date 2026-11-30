"""Record a batch-one token stream at its consumer. Diagnostics never authorize the system gate."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import nullcontext
import numpy as np

from budget_scope import cgroup
from harpq.anchor_wire import encode_request,score_events
from harpq.integrity import sha256_file


def capture(cmd,request,stderr,*,io=None,spin=None):
    env=None
    if spin is not None:
        from harpq.k_spin import child_env,WATCH,stat_ticks
        env=child_env(spin["policy"],os.environ);spin.update(ticks=[],hz=os.sysconf("SC_CLK_TCK"))
    launch=time.monotonic_ns();events=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,env=env) as proc:
        try:proc.stdin.write(request.encode('ascii'));proc.stdin.close()
        except BrokenPipeError:pass
        for line in proc.stdout:
            received=time.monotonic_ns()
            events.append((line.decode('ascii').rstrip('\n'),received))
            if io is not None:
                counters=dict(line.split(":") for line in Path(f"/proc/{proc.pid}/io").read_text().splitlines())
                io.append([proc.pid,int(counters["read_bytes"])])
            if spin is not None:
                p=Path(f"/proc/{proc.pid}")
                if not spin["ticks"]:
                    selected={k.encode() for k in WATCH}
                    spin["env"]={k.decode():v.decode() for entry in (p/"environ").read_bytes().split(b"\0")
                                 for k,sep,v in [entry.partition(b"=")] if sep and k in selected}
                spin["ticks"].append(stat_ticks(proc.pid,(p/"stat").read_text()))
        rc=proc.wait()
    return launch,events,rc


def main(a):
    from harpq import mixtral_wsl as wsl
    selected=os.environ['CUDA_VISIBLE_DEVICES']
    g=cgroup(a.gib);a.out.mkdir(mode=0o700)
    if a.sha!=sha256_file(a.panel):raise ValueError('panel seal mismatch')
    ids=np.load(a.panel,allow_pickle=False)
    if ids.ndim!=2 or ids.dtype!=np.int64 or not 0<=a.row<len(ids):raise ValueError('invalid panel')
    request=encode_request(ids[a.row].tolist(),a.horizon,a.mode)
    if not a.command or not Path(a.command[0]).is_absolute():raise ValueError('absolute child executable required')
    # This specific client acquires and verifies the same GPU lock internally.
    child_locks=(a.command[:3]==[sys.executable,"-u","scripts/run_k_request.py"] and "--wire" in a.command)
    with (nullcontext() if child_locks else wsl.gpu_lock(selected)):
        idle=wsl.check_idle(selected);wsl.verify_cuda_mask(selected)
        cold=None
        if getattr(a,"k_fixture",None):
            from k_wire_weights import cold_view
            root,seal=a.k_fixture
            cold=cold_view(Path(root),seal,"packet" if child_locks else "q4")
        table_cold=None
        if child_locks and "--attestation" in a.command:
            import mmap,stat
            from anchor_private_weights import resident
            from budget_scope import cold_private
            path,pin=a.command[a.command.index("--attestation")+1:][:2];p=Path(path)
            if p.name!="fixture.hqat" or not os.statvfs(p).f_flag & os.ST_RDONLY or stat.S_IMODE(p.stat().st_mode)!=0o400:
                raise ValueError("expected read-only private attestation")
            pages=cold_private(p.parent,[p]);n,after=resident(p)
            if n!=pages or after:raise ValueError("attestation not cold")
            table_cold=dict(pin=pin,bytes=p.stat().st_size,page_size=mmap.PAGESIZE,pages=pages,after=after)
        io=[] if getattr(a,"client_io",False) else None
        spin=dict(policy=a.spin) if getattr(a,"spin",None) else None
        with (a.out/'stderr').open('xb') as err:launch,events,rc=capture(a.command,request,err,io=io,spin=spin)
    raw=dict(purpose='WSL protocol diagnostic; not a capped comparison',gpu=selected,idle=idle,
             mode=a.mode,request=request,row=a.row,panel=a.sha,command=a.command,launch=launch,events=events,
             rc=rc,stderr=sha256_file(a.out/'stderr'),cgroup=g.name,limit=int((g/'memory.max').read_text()),
             swap=int((g/'memory.swap.max').read_text()),peak=int((g/'memory.peak').read_text()),
             memory_events=(g/'memory.events').read_text(),client_vram_cap=None,filesystem_cold_verified=False)
    if cold is not None:raw.update(cold=cold,filesystem_cold_verified=True,swap_current=int((g/'memory.swap.current').read_text()))
    if io is not None:raw["client_io"]=io
    if table_cold is not None:raw["cold_attestation"]=table_cold
    if spin is not None:raw["spin"]=spin
    with (a.out/'raw.json').open('x') as f:json.dump(raw,f,sort_keys=True)
    if rc:raise RuntimeError(f'child failed ({rc}); retained raw events and stderr')
    v=score_events(launch,events,request,a.mode)
    with (a.out/'scores.json').open('x') as f:json.dump(v,f,sort_keys=True)
    print(a.out.name,v['tokens'],v['stop'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k-fixture",nargs=2,metavar=("ROOT","SHA256"))
    p.add_argument("--client-io",action="store_true",help="sample the real child PID after timestamping each arrival")
    p.add_argument("--spin",choices=("default","zero"))
    p.add_argument('panel',type=Path);p.add_argument('sha');p.add_argument('row',type=int)
    p.add_argument('horizon',type=int);p.add_argument('mode',choices=('own','common'))
    p.add_argument('gib',type=int,choices=(2,4));p.add_argument('out',type=Path)
    p.add_argument('command',nargs=argparse.REMAINDER)
    main(p.parse_args())
