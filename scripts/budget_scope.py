"""One disposable, no-swap systemd user unit and private MPS daemon per evidence run (Linux only)."""
import argparse
import ctypes as ct
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
import time


def witness():
    rt=ct.CDLL('libcudart.so.12');ptr=ct.c_void_p();codes=[]
    for mib in (16,2561,16):
        rc=rt.cudaMalloc(ct.byref(ptr),ct.c_size_t(mib<<20));codes.append(rc)
        if not rc and rt.cudaFree(ptr)!=0:raise RuntimeError('probe release failed')
        rt.cudaGetLastError()
    if codes!=[0,2,0]:raise RuntimeError(f'GPU cap not enforced: {codes}')
    return codes


def read_bytes():
    return int(dict(line.split(':') for line in Path('/proc/self/io').read_text().splitlines())['read_bytes'])


def cgroup(gib):
    return cgroup_mib(gib*1024)


def cgroup_mib(mib):
    entry=next(s[3:] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    p=Path('/sys/fs/cgroup')/entry.lstrip('/')
    if (p.name.startswith('run-') and int((p/'memory.max').read_text())==mib<<20
            and (p/'memory.swap.max').read_text().strip()=='0'):
        return p
    raise RuntimeError('worker is not inside the requested transient no-swap memory envelope')


def cold_private(root,files):
    """Evict only independent, experiment-owned copies; mincore checks each page without faulting it."""
    libc=ct.CDLL(None,use_errno=True)
    pages=0
    for f in files:
        if (f.is_symlink() or not f.resolve().is_relative_to(root.resolve()) or f.stat().st_nlink!=1
                or f.stat().st_uid!=os.getuid()):raise ValueError('expected a private single-link fixture')
        size=f.stat().st_size
        if not size:continue
        count=(size+mmap.PAGESIZE-1)//mmap.PAGESIZE
        with f.open('rb') as src:
            os.fsync(src.fileno())
            for _ in range(5):
                os.posix_fadvise(src.fileno(),0,0,os.POSIX_FADV_DONTNEED)
                with mmap.mmap(src.fileno(),size,access=mmap.ACCESS_COPY) as view:
                    addr=ct.addressof(ct.c_char.from_buffer(view));bits=(ct.c_ubyte*count)()
                    if libc.mincore(ct.c_void_p(addr),ct.c_size_t(size),bits):
                        raise OSError(ct.get_errno(),'mincore')
                    if not any(b&1 for b in bits):break
                time.sleep(.1)
            else:raise RuntimeError('model file still resident: '+str(f))
        pages+=count
    return pages


def save(path,value):
    with path.open('x') as f:json.dump(value,f,sort_keys=True,allow_nan=False)


def run(a):
    import numpy as np
    from harpq.integrity import sha256_file
    from audit_mistral_quality import IDS_SHA
    cg=cgroup(a.host_gib)
    root=a.root.resolve()
    if not root.name.startswith('harpq-budget.') or root.stat().st_mode&0o077:
        raise ValueError('fresh private experiment directory required')
    from harpq.read_budget_quality import IDS_SHA as TEACHER_IDS_SHA
    teacher=getattr(a,'teacher',None)
    kv=getattr(a,'kv_shift',None)
    repaired=getattr(a,'repaired_study',False)
    expected=TEACHER_IDS_SHA if teacher else IDS_SHA
    if repaired:
        from harpq.repaired_envelope import UPPER_IDS,PACKAGE,CONTROL,case
        host,ram,is_native=case(a.host_gib,a.arm)
        expected=UPPER_IDS
        if (ram!=a.cache_ram_mib or is_native!=a.read_limit_pilot or
                sha256_file(root/'fixtures/full/receipt.json')!=PACKAGE or
                sha256_file(root/'prefix-control')!=CONTROL):raise ValueError('wrong repaired envelope')
    if kv:
        from kv_shift_data import CAL
        expected=CAL
    blind=getattr(a,'blind_row',None)
    if blind is not None:
        from harpq.blind_dense import PROMPTS,prompt_at
        if not repaired or not a.sustained or teacher or kv or hasattr(a,'auth32_row'):
            raise ValueError('incompatible blind experiment')
        expected=PROMPTS
    if sha256_file(a.ids)!=expected:raise ValueError('wrong study input')
    source_ids=np.load(a.ids,allow_pickle=False)
    cohort=getattr(a,'cohort_width',None)
    adaptive=getattr(a,'read_limit_pilot',False)
    ids=source_ids[:2,:16].tolist() if cohort else source_ids[1 if a.sustained or adaptive else 0,:16].tolist()
    if repaired:ids=source_ids[getattr(a,'auth32_row',0),:16].tolist()
    if blind is not None:ids=prompt_at(source_ids,blind)
    if teacher:ids=source_ids[a.sample_index,:19].tolist()
    if kv:ids=source_ids[0,:64].tolist()
    out=root/a.name;out.mkdir(mode=0o700)
    for sub in ('pipe','logs'):(out/sub).mkdir(mode=0o700)
    env=dict(os.environ,CUDA_MPS_PIPE_DIRECTORY=str(out/'pipe'),CUDA_MPS_LOG_DIRECTORY=str(out/'logs'),
             CUDA_MPS_PINNED_DEVICE_MEM_LIMIT='0=2560M',HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    native=a.arm=='harp';g=256;r=a.cache_ram_mib
    weights=root/'fixtures/full' if native else root/('fixtures/q4.gguf' if a.arm=='q4' else 'mistral-q6_k.gguf')
    files=sorted(f for f in weights.rglob('*') if f.is_file()) if native else [weights]
    pages=cold_private(root,files)
    subprocess.run(['nvidia-cuda-mps-control','-d'],env=env,check=True,timeout=20)
    try:
        launch=time.monotonic_ns()
        control=(Path(__file__).resolve().parents[1]/'build/sustained-control') if a.sustained else root/'prefix-control'
        cmd=([sys.executable,str(Path(__file__).with_name('budget_native.py')),str(weights),str(a.library),str(out),
              str(g),str(r),str(launch)]+(['--compact-ram'] if a.compact_ram else [])+(['--phases'] if a.phases else [])
              +(['--'+a.sources+'-sources'] if a.sources else []) if native else
             [str(control),str(weights),'14' if a.arm=='q4' else '10','16',str(launch)])
        if a.sustained:cmd.append('--sustained')
        if adaptive:cmd.append('--read-limit-pilot')
        if repaired and native:cmd.append('--repaired-study')
        if getattr(a,'opening',None):cmd.append('--opening-'+a.opening)
        if getattr(a,'auth_workers',None):cmd.append('--auth-'+a.auth_workers)
        if getattr(a,'history_verify',False):cmd.append('--history-verify')
        if teacher:cmd.append('--teacher-'+teacher)
        if kv:
            cmd=[sys.executable,str(Path(__file__).with_name('budget_kv_shift.py')),str(weights),str(a.library),
                 str(out),kv]
            if a.sources=='extent':cmd.append('--extent-reads')
        if cohort and native:
            cmd=[sys.executable,str(Path(__file__).with_name('budget_cohort.py')),str(weights),str(a.library),
                 str(out),str(launch),str(cohort)]
        elif cohort:
            control=Path(__file__).resolve().parents[1]/'build/cohort-control'
            cmd=[str(control),str(weights),'10','16',str(launch),'--cohort-'+str(cohort)]
        wire=[token for request in ids for token in request] if cohort else ids
        with (out/'stdout').open('x') as stdout,(out/'stderr').open('x') as stderr:
            rc=subprocess.run(cmd,input=' '.join(map(str,wire)),text=True,env=env,stdout=stdout,stderr=stderr).returncode
    finally:
        subprocess.run(['nvidia-cuda-mps-control'],input='quit\n',text=True,env=env,timeout=30,check=True)
    data=dict(arm=a.arm,ids=ids,launch=launch,rc=rc,host_gib=a.host_gib,gpu_mib=2560,
              file_pages=pages,cold_resident_pages=0,cache_mib=[g,r] if native else None,
              cgroup=cg.name,limit=int((cg/'memory.max').read_text()),swap=int((cg/'memory.swap.max').read_text()),
              peak=int((cg/'memory.peak').read_text()),events=dict((k,int(v)) for k,v in
              (line.split() for line in (cg/'memory.events').read_text().splitlines())),
              stdout=sha256_file(out/'stdout'),stderr=sha256_file(out/'stderr'))
    if a.compact_ram:data['ram_layout']='compact'
    if a.phases:data['phases']=True
    if a.sources:data['sources']=a.sources
    if cohort:data['cohort_width']=cohort
    if adaptive:data['aligned_read_budget_bytes']=4<<30
    if repaired:data.update(repaired_study=PACKAGE,fixture_control=CONTROL)
    if getattr(a,'opening',None):data['opening']=a.opening
    if getattr(a,'auth_workers',None):data['auth_workers']=a.auth_workers
    if hasattr(a,'auth32_row'):data['auth32_row']=a.auth32_row
    if blind is not None:data.update(blind_row=blind,prompt_file=PROMPTS)
    if getattr(a,'history_verify',False):data['history_verify']=True
    if teacher:data.update(teacher=teacher,sample_index=a.sample_index,aligned_read_budget_bytes=4<<30)
    if kv:data.update(kv_shift=kv,sample_index=0,aligned_read_budget_bytes=4<<30)
    if cohort and not native:data['control_sha256']=sha256_file(control)
    if a.sustained:
        data['sustained']=True
        if not native:data['control_sha256']=sha256_file(control)
    save(out/'scope.json',data)
    print(a.name,'rc',rc,'peak MiB',round(data['peak']/2**20),data['events'],flush=True)
    if rc:raise RuntimeError('model failed; retain this condition: '+str(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','library','ids'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=('harp','q4','q6'),required=True)
    p.add_argument('--host-gib',choices=(2,4),type=int,required=True)
    p.add_argument('--cache-ram-mib',choices=(256,1280),type=int,default=256)
    p.add_argument('--name',required=True)
    p.add_argument('--read-limit-pilot',action='store_true',help='W4/W6 admission at a 4 GiB per-forward read limit')
    p.add_argument('--teacher',choices=('w4','adaptive'),help='score an independent frozen 19-position teacher history')
    p.add_argument('--sample-index',type=int,choices=(0,31))
    p.add_argument('--kv-shift',choices=('uniform','shift'),help='complete eight-group matched-byte prompt pilot')
    p.add_argument('--sustained',action='store_true',help='fixed second input window; stop at EOS or 32 greedy tokens')
    p.add_argument('--cohort-width',choices=(1,2),type=int,help='two independent requests under fixed pilot budgets')
    p.add_argument('--compact-ram',action='store_true')
    p.add_argument('--phases',action='store_true',help='capture exclusive host clocks with a diagnostic native library')
    p.add_argument('--sources',choices=('packet','stage','extent'),help='direct source and bounded read experiment')
    a=p.parse_args()
    if a.kv_shift and (a.teacher or a.read_limit_pilot or a.sustained or a.cohort_width or a.phases or
            a.arm!='harp' or a.host_gib!=4 or a.cache_ram_mib!=1280 or not a.compact_ram or a.sources not in ('stage','extent')):
        p.error('wrong KV shift pilot configuration')
    if (a.teacher is None)!=(a.sample_index is None) or (a.teacher and (a.arm!='harp' or a.host_gib!=4
            or a.cache_ram_mib!=1280 or not a.compact_ram or a.sources!='stage' or a.sustained
            or a.read_limit_pilot or a.cohort_width or a.phases)):p.error('wrong teacher-forced setup')
    if a.read_limit_pilot and (a.arm!='harp' or not a.compact_ram or a.sources!='stage' or a.sustained
            or a.cohort_width or a.phases):p.error('wrong aligned read-limit pilot setup')
    if a.cohort_width and (a.arm not in ('harp','q6') or a.host_gib!=4 or a.sustained or a.phases or
            (a.arm=='harp' and (a.cache_ram_mib!=1280 or not a.compact_ram or a.sources!='stage'))):
        p.error('wrong two-request experiment setup')
    if (a.compact_ram or a.phases or a.sources) and a.arm!='harp':p.error('HARP-Q-only layout or diagnostic option')
    if not a.name.isalnum():p.error('name must be an unused alphanumeric run ID')
    run(a)
