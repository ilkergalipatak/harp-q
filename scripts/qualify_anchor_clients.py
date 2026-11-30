"""Development-only four/32-token qualification. Never starts or configures MPS."""
import argparse,json,os,platform,sys,time
from io import BytesIO
from pathlib import Path
import numpy as np
from anchor_private_weights import cold
from audit_anchor_wire import CAL
from budget_scope import cgroup
from anchor_live_client import capture,snapshot
from harpq.anchor_mps import native_only
from harpq.anchor_wire import encode_request,score_events
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq import mixtral_wsl as wsl


def memory_sample(group,label,pid=None):
    def counters(path):return {k:int(v) for k,v in (l.split() for l in path.read_text().splitlines())}
    stat=counters(group/'memory.stat');rec=dict(label=label,at=time.monotonic_ns(),
        current=int((group/'memory.current').read_text()),peak=int((group/'memory.peak').read_text()),
        events=counters(group/'memory.events'),stat={k:stat[k] for k in
        ('anon','file','file_mapped','pgfault','pgmajfault','workingset_refault_file')})
    if pid is not None and (Path('/proc')/str(pid)/'io').exists():
        try:rec['model_read_bytes']=counters(Path('/proc')/str(pid)/'io')['read_bytes:']
        except ProcessLookupError:pass
    return rec


def run(a):
    own=getattr(a,'q4_own',False)
    if a.mode=='cap':native_only(platform.system(),platform.release())
    if own and (a.arm,a.horizon)!=('q4',4):raise ValueError('four-token Q4 comparator required')
    spec=getattr(a,'native_profile',None);native=None
    if bool(spec)!=(own and a.mode=='cap'):raise ValueError('native Q4 own requires preregistration')
    if spec:
        from harpq.micro_native_pair import load_profile
        native=load_profile(Path(spec[0]),spec[1])
    group=cgroup(a.gib);gpu=wsl.full_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    root=a.weights;h=root/'harp';bin=a.bin;out=a.out;out.mkdir(mode=0o700)
    raw=dict(mode=a.mode,arm=a.arm,gib=a.gib,gpu=gpu,kernel=platform.release(),events=[],client_cap_mib=None,
             cgroup=group.name,horizon=a.horizon,comparison_eligible=False)
    def phase(name,pid=None):
        if a.phases:raw.setdefault('phases',[]).append(memory_sample(group,name,pid))
    try:
        if any(not p.is_dir() or any(p.iterdir()) or not any(l.split()[4]==str(p) and ' - tmpfs ' in l
                   for l in Path('/proc/self/mountinfo').read_text().splitlines()) for p in a.hidden) or len(set(a.hidden))!=5:
            raise ValueError('original source trees not hidden')
        cmd=([sys.executable,'-u','scripts/anchor_wire_harp.py',h/'shared',h/'packs',h/'quality.json',h/'chosen.bin',
              a.crc,a.fused,out/'model.json',str(a.gib),'common',*a.hidden[:2],'--auth-workers','4','--fenced-upload',
              '--client-witness',bin/'libclient.so'] if a.arm=='harp' else
             [bin/'wire-control',root/'q4/model.gguf','14','16','0','--wire-own' if own else '--wire-common'])
        cmd=list(map(str,cmd));raw.update(command=cmd,client_lib=sha256_file(bin/'libclient.so'),executable=sha256_file(Path(cmd[0])))
        panel=CAL
        if own:
            from audit_anchor_admission import LIB,Q4_BIN
            from harpq.micro_client import WIKI_REQUEST_SHA,q4_request
            pins=(native['witness'],native['q4_exe']) if native else (LIB,Q4_BIN)
            if (raw['client_lib'],raw['executable'])!=pins:raise ValueError('wrong qualified Q4 binary')
            if native:
                if a.seal!=native['q4_seal']:raise ValueError('wrong native Q4 private fixture')
                raw['native_profile_sha256']=spec[1]
            panel=WIKI_REQUEST_SHA;req=q4_request(sys.stdin.read(2048))
        else:
            ids=np.load(BytesIO(bound_bytes(a.cal,CAL,65536)),allow_pickle=False);req=encode_request(ids[0].tolist(),a.horizon,'common')
        with wsl.gpu_lock(gpu):
            pre=snapshot(gpu) if a.mode=='cap' else wsl.check_idle(gpu)
            if native:
                from harpq.micro_native_pair import check_server
                check_server(native,pre,raw['kernel'])
            phase('before-cold')
            raw.update(pre=pre,panel=panel,request=req,cold=cold(root,a.arm,root/'seal.json',a.seal))
            phase('before-launch')
            capture(cmd,req,gpu,a.mode,pre,out,raw,phase)
            phase('exit')
        if raw['rc'] or 'reply' not in raw:raise ValueError('incomplete model or client witness')
        if native:
            from harpq.micro_native_pair import bind_client
            bind_client(native,raw,'q4')
        raw['scores']=score_events(raw['launch'],raw['events'],req,'own' if own else 'common')
    except Exception as e:
        raw['error']=str(e);raise
    finally:
        raw.update(limit=int((group/'memory.max').read_text()),swap=int((group/'memory.swap.max').read_text()),
                   peak=int((group/'memory.peak').read_text()),memory_events=(group/'memory.events').read_text())
        if (out/'stderr').exists():raw['stderr']=sha256_file(out/'stderr')
        with (out/'raw.json').open('x') as f:json.dump(raw,f,sort_keys=True,allow_nan=False)
    print(a.arm,a.gib,raw['scores']['tokens'],raw['reply'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('identity','cap'));p.add_argument('arm',choices=('harp','q4'))
    p.add_argument('gib',type=int,choices=(2,4))
    for k in ('weights','bin','cal','crc','fused','out'):p.add_argument(k,type=Path)
    p.add_argument('seal');p.add_argument('hidden',type=Path,nargs=5)
    p.add_argument('--phases',action='store_true',help='untimed diagnosis: sample memory counters at each emission')
    p.add_argument('--horizon',type=int,choices=(4,32),default=4)
    p.add_argument('--q4-own',action='store_true',help='same four-token prompt as the current eight-page worker on stdin')
    p.add_argument('--native-profile',nargs=2,metavar=('JSON','SHA256'))
    run(p.parse_args())
