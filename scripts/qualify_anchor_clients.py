"""Development-only four/32-token qualification. Never starts or configures MPS."""
import argparse,json,os,platform,selectors,socket,stat,struct,subprocess,sys,time
from io import BytesIO
from pathlib import Path
import numpy as np
from anchor_private_weights import cold
from audit_anchor_wire import CAL
from budget_scope import cgroup
from harpq.anchor_mps import check_exchange,client_limit,native_only,server_limit
from harpq.anchor_wire import encode_request,score_events
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq import mixtral_wsl as wsl


def snapshot(gpu,pid=None):
    native_only(platform.system(),platform.release())
    pipe=Path(os.environ['CUDA_MPS_PIPE_DIRECTORY'])
    if (pipe!=pipe.resolve() or pipe==Path('/tmp/nvidia-mps') or not pipe.is_dir() or
        pipe.stat().st_uid!=os.getuid() or stat.S_IMODE(pipe.stat().st_mode)!=0o700):
        raise ValueError('dedicated owner-only MPS endpoint required')
    def query(cmd):
        return subprocess.check_output(['nvidia-cuda-mps-control'],input=cmd+'\n',text=True,timeout=8).strip()
    def smi(arg):
        return subprocess.check_output(['nvidia-smi','-i','0',arg,'--format=csv,noheader,nounits'],text=True,timeout=8).strip()
    uuid,name,free=smi('--query-gpu=uuid,name,memory.free').split(', ')
    if uuid!=gpu or name!='NVIDIA GeForce RTX 4090' or int(free)<3072:raise ValueError('GPU identity/headroom')
    servers=query('get_server_list')
    if not servers.isdecimal():raise ValueError('one preconfigured private MPS server required')
    server=int(servers)
    if (Path('/proc')/servers).stat().st_uid!=os.getuid():raise ValueError('foreign MPS server')
    # Field 22, after the potentially spaced comm field in parentheses.
    start=int((Path('/proc')/servers/'stat').read_text().rsplit(')',1)[1].split()[19])
    clients=query('get_client_list '+servers);limit=query(f'get_device_pinned_mem_limit {servers} {gpu}')
    if server_limit(servers,limit)!=server or clients.split()!=([] if pid is None else [str(pid)]):
        raise ValueError('nonexclusive or unexpected MPS client set')
    if pid is not None:client_limit(servers,clients,limit,pid)
    processes=smi('--query-compute-apps=pid').split()
    if any(v not in {servers,str(pid)} for v in processes):raise ValueError('other GPU workload present')
    return dict(server=server,start=start,limit=limit,clients=clients,gpu=gpu,free_mib=int(free),
                pipe=str(pipe),pipe_inode=pipe.stat().st_ino,processes=processes)


def packet(sock,pid):
    value,aux,flags,_=sock.recvmsg(160,socket.CMSG_SPACE(12))
    creds=[struct.unpack('3i',v) for lev,typ,v in aux if lev==socket.SOL_SOCKET and typ==socket.SCM_CREDENTIALS]
    if not value or flags or len(creds)!=1 or creds[0][:2]!=(pid,os.getuid()):raise ValueError('wrong kernel sender or incomplete packet')
    return value.decode('ascii'),creds[0][0]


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


def capture(cmd,request,gpu,mode,pre,out,raw,phase):
    # Same parent records the live token pipe and checks the private kernel-authenticated side channel.
    with selectors.DefaultSelector() as sel:
        parent,child=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        with parent,child,(out/'stderr').open('xb') as err:
            parent.setsockopt(socket.SOL_SOCKET,socket.SO_PASSCRED,1)
            env=dict(os.environ,HARPQ_ADMISSION_FD=str(child.fileno()))
            if mode=='cap':env['CUDA_MPS_PINNED_DEVICE_MEM_LIMIT']=gpu+'=2560M'
            raw['launch']=time.monotonic_ns()
            with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,pass_fds=(child.fileno(),),env=env) as proc:
                raw['pid']=proc.pid;child.close();buf=b'';hello=None
                try:
                    proc.stdin.write(request.encode('ascii'));proc.stdin.close()
                    sel.register(parent,selectors.EVENT_READ,'witness');sel.register(proc.stdout,selectors.EVENT_READ,'tokens')
                    until=time.monotonic()+180
                    while sel.get_map():
                        if time.monotonic()>until:raise TimeoutError('qualification time limit')
                        for key,_ in sel.select(1):
                            if key.data=='tokens':
                                data=os.read(key.fd,4096);when=time.monotonic_ns()
                                if not data:
                                    if buf:raise ValueError('incomplete token record')
                                    sel.unregister(key.fd);continue
                                buf+=data
                                while b'\n' in buf:
                                    line,buf=buf.split(b'\n',1);raw['events'].append([line.decode('ascii'),when])
                                    phase('event-'+str(len(raw['events'])-1),proc.pid)
                                if len(buf)>512 or len(raw['events'])>raw['horizon']+1:raise ValueError('oversized development stream')
                            elif hello is None:
                                hello,peer=packet(parent,proc.pid)
                                if hello!=f'CLIENT {proc.pid} {gpu}':raise ValueError('wrong live CUDA context')
                                raw.update(hello=hello,peer=peer)
                                raw['live_exe']=os.readlink(f'/proc/{proc.pid}/exe')
                                raw['live_scope']=Path(f'/proc/{proc.pid}/cgroup').read_text().strip()
                                if raw['live_scope']!=Path('/proc/self/cgroup').read_text().strip():
                                    raise ValueError('child outside measured cgroup')
                                if mode=='cap':
                                    post=snapshot(gpu,proc.pid)
                                    if any(pre[k]!=post[k] for k in ('server','start','pipe','pipe_inode','limit','gpu')):
                                        raise ValueError('MPS configuration changed')
                                    raw['post']=post
                                parent.sendall(b'C' if mode=='cap' else b'I')
                            else:
                                reply,peer=packet(parent,proc.pid);raw['reply']=reply
                                raw['client_cap_mib']=check_exchange(mode,hello,reply,proc.pid,peer,gpu)
                                sel.unregister(parent)
                    raw['rc']=proc.wait(timeout=15)
                finally:
                    if proc.poll() is None:proc.kill()
                    raw['rc']=proc.wait()


def run(a):
    if a.mode=='cap':native_only(platform.system(),platform.release())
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
             [bin/'wire-control',root/'q4/model.gguf','14','16','0','--wire-common'])
        cmd=list(map(str,cmd));raw.update(command=cmd,client_lib=sha256_file(bin/'libclient.so'),executable=sha256_file(Path(cmd[0])))
        ids=np.load(BytesIO(bound_bytes(a.cal,CAL,65536)),allow_pickle=False);req=encode_request(ids[0].tolist(),a.horizon,'common')
        with wsl.gpu_lock(gpu):
            pre=snapshot(gpu) if a.mode=='cap' else wsl.check_idle(gpu)
            phase('before-cold')
            raw.update(pre=pre,panel=CAL,request=req,cold=cold(root,a.arm,root/'seal.json',a.seal))
            phase('before-launch')
            capture(cmd,req,gpu,a.mode,pre,out,raw,phase)
            phase('exit')
        if raw['rc'] or 'reply' not in raw:raise ValueError('incomplete model or client witness')
        raw['scores']=score_events(raw['launch'],raw['events'],req,'common')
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
    run(p.parse_args())
