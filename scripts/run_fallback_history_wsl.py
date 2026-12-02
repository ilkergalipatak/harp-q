"""Launch matched whole-model histories with full down tails and target labels inaccessible."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from harpq import qlang
from harpq.stream_transfer import ARMS as DEV_ARMS,inputs
from harpq.rank_overlap_clock import validate_mode
from harpq.rank_budget import FREE,validate_budget
from harpq.sidecar_admission import inventory,MISTRAL_BYTES
from harpq.physical_cohort import PROMPT_DEV
from harpq.down_generation import PACK,DOWNS
from harpq.fallback_history import depth
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_pack import wire_name
from audit_qcompact import MANIFEST

CAT='a35ca884e2c3ade64dbee910d1de1ce8cbe42b7f840d99581b34ea994b55d868'

def launch(a):
    startup=a.first_token_admission
    if startup and (a.arms!=['learned-prompt-union'] or a.dev_row is not None or a.host_gib!=2):
        raise ValueError('first-token study requires the registered learned prompt')
    window=a.decode_window
    if a.ram_parent_lib and (a.arms!=['dev-learned'] or not a.early_down_rank or startup or window or a.projection_clock):
        raise ValueError('RAM parent study requires the registered healthy learned decode')
    if a.repair_window and window is None:raise ValueError('repair requires the decode-window study')
    if window is not None and (startup or a.arms!=[FREE] or a.dev_row not in (0,32) or a.host_gib!=2 or
            not a.early_down_rank or a.projection_clock):raise ValueError('unsupported paired decode study')
    if a.capture_gap and startup!='selected' and window is None:raise ValueError('gap capture requires selected admission')
    validate_budget(a.host_gib,a.arms)
    validate_mode(a.early_down_rank,a.arms,a.projection_clock)
    spot=a.dev_row is not None
    if a.projection_clock and not set(a.arms)<={'decode-full','decode-queue'}:raise ValueError('projection clock arms')
    if any((arm in (*DEV_ARMS,FREE))!=spot for arm in a.arms):raise ValueError('wrong input for arm')
    panel=np.load(BytesIO(bound_bytes(a.panel,PROMPT_DEV if spot else qlang.PINS['fit'],65536)),allow_pickle=False)
    if spot:row=inputs(panel,a.dev_row)
    else:
        if panel.shape!=(32,65) or panel.dtype!=np.int64:raise ValueError('fit input')
        row=panel[0]
    names=json.loads(bound_bytes(a.original/'manifest.json',MANIFEST,1<<20))['matrices']
    catalog=json.loads(bound_bytes(a.leaves/'catalog.json',CAT,65536))['matrices']
    if set(catalog)!=DOWNS or sha256_file(a.mc1/'manifest.json')!=PACK:raise ValueError('sidecars')
    if startup:
        from budget_scope import read_bytes
        start_io=read_bytes()
    tick=time.monotonic_ns()
    present,scanned=inventory(a.leaves,catalog,MISTRAL_BYTES,'selected' if window is not None else startup or 'whole')
    if window is not None:
        bound_bytes(window/'catalog.json',CAT,65536)
        if set(present)!=DOWNS:raise ValueError('registered prompt bank incomplete')
        win_present,_=inventory(window,catalog,MISTRAL_BYTES,'selected')
    scan_ns=time.monotonic_ns()-tick
    if startup:scan_guest=read_bytes()-start_io
    src=Path(__file__).resolve().parents[1];locks=Path.home()/'.cache/harpq-gpu-locks'
    for arm in a.arms:
        full=arm in ('full','decode-full')
        out=a.work/arm;out.mkdir(mode=0o700);(out/'tmp').mkdir()
        cmd=['systemd-run','--user','--quiet','--scope','-p',f'MemoryMax={a.host_gib}G','-p','MemorySwapMax=0','--',
             'bwrap','--ro-bind','/','/','--dev-bind','/dev','/dev','--proc','/proc','--tmpfs',a.root,'--unshare-net']
        def bind(f,to=None):cmd.extend(('--ro-bind',f,to or f))
        for f in [src,Path(sys.prefix),a.root/'lib',a.original/'manifest.json',a.shared,a.maps,a.probe,a.group,
                  a.rows,a.queue,a.crc,a.kernel,a.band]:bind(f)
        if a.ram_parent_lib:bind(a.ram_parent_lib)
        if not full:bind(a.leaves/'catalog.json')
        if arm in ('learned','learned-prompt-union','decode-serial','decode-queue','dev-learned',FREE):bind(a.table)
        if arm=='decode-queue' or spot:bind(a.down_ring)
        bind(a.mc1/'manifest.json',a.original/'mc1.json')
        for n in names:
            dw=n in DOWNS
            if dw and not full and n in present:bind(a.leaves/(n+'.mbl1'))
            if dw and window is not None and window!=a.leaves and n in win_present:bind(window/(n+'.mbl1'))
            root=a.mc1 if dw else a.group if n.endswith('.up_proj') else a.original
            for j in range(depth(n,full=full)):
                file=f'{wire_name(n) if dw else n}.{j}';bind(root/file,a.original/file)
        cmd+=['--bind',out,out,'--bind',locks,locks,'--chdir',src,'--',sys.executable,'-u',
              'scripts/fallback_history_device.py',arm,a.original,a.shared,a.maps,a.probe,a.group,a.rows,a.queue,
              a.crc,a.kernel,a.band,a.leaves,a.table,out,CAT,'--host-gib',str(a.host_gib)]
        if arm=='decode-queue' or spot:cmd+=['--down-ring',a.down_ring]
        if a.projection_clock:cmd+=['--projection-clock']
        if a.early_down_rank:cmd+=['--early-down-rank']
        if a.ram_parent_lib:cmd+=['--ram-parent-lib',a.ram_parent_lib]
        if startup:cmd+=['--first-token-admission',startup]
        if a.capture_gap:cmd+=['--capture-gap']
        if window is not None:cmd+=['--decode-window',window]
        if a.repair_window:cmd+=['--repair-window']
        print('starting',arm,flush=True)
        with (out/'worker.log').open('x') as f:
            count=24 if arm.startswith('decode-') else 16 if arm in ('learned-prompt-union',FREE) else 64
            data=' '.join(map(str,row[:count])).encode();env=dict(os.environ,TMPDIR=str(out/'tmp'))
            if startup or window is not None:
                if startup:print('HARPQ_ADMISSION',startup,scanned,scan_ns,len(present),scan_guest,flush=True)
                with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env) as proc:
                    proc.stdin.write(data);proc.stdin.close()
                    for line in proc.stdout:
                        if line.startswith((b'HARPQ_FIRST_ID ',b'HARPQ_DECODE_ID ')):print(line.decode('ascii').strip(),flush=True)
                        f.write(line.decode(errors='replace'))
                    ret=proc.wait()
            else:
                ret=subprocess.run(cmd,input=data,stdout=f,stderr=subprocess.STDOUT,env=env).returncode
        if ret:
            diagnostic=(out/'worker.log').read_text()[-2400:]
            if window is not None:diagnostic='\n'.join(s for s in diagnostic.splitlines() if not s.startswith('HARPQ_DECODE_ID '))
            raise RuntimeError(diagnostic)
        print('sealed',arm,sha256_file(out/'result.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','root','original','mc1','shared','maps','probe','group','rows','queue','crc','kernel',
              'band','leaves','table','panel'):p.add_argument(k,type=Path)
    p.add_argument('--arms',nargs='+',choices=('ordinary','learned','full','learned-prompt-union','decode-serial','decode-queue','decode-full',*DEV_ARMS,FREE),default=['ordinary','learned'])
    p.add_argument('--host-gib',type=int,choices=(2,4),default=2)
    p.add_argument('--dev-row',type=int,choices=(0,32))
    p.add_argument('--down-ring',type=Path);p.add_argument('--projection-clock',action='store_true')
    p.add_argument('--early-down-rank',action='store_true')
    p.add_argument('--ram-parent-lib',type=Path)
    p.add_argument('--first-token-admission',choices=('whole','selected'));p.add_argument('--capture-gap',action='store_true')
    p.add_argument('--decode-window',type=Path)
    p.add_argument('--repair-window',action='store_true')
    launch(p.parse_args())
