"""Linux live CUDA-client witness shared by both model supervisors (stdlib only)."""
import os
from pathlib import Path
import platform
import selectors
import socket
import stat
import struct
import subprocess
import time
from harpq.anchor_mps import check_exchange,client_limit,native_only,server_limit
from harpq.integrity import sha256_file


def witness_mapping(lines,path):
    info=path.stat()
    for line in lines:
        fields=line.split(None,5)
        if len(fields)!=6 or 'x' not in fields[1] or fields[5].endswith(' (deleted)'):continue
        dev=tuple(int(v,16) for v in fields[3].split(':'))
        if dev==(os.major(info.st_dev),os.minor(info.st_dev)) and int(fields[4])==info.st_ino:return
    raise ValueError('registered witness has no executable mapping in actual model process')


def snapshot(gpu,pid=None):
    native_only(platform.system(),platform.release())
    pipe=Path(os.environ['CUDA_MPS_PIPE_DIRECTORY'])
    if (pipe!=pipe.resolve() or pipe==Path('/tmp/nvidia-mps') or not pipe.is_dir() or
        pipe.stat().st_uid!=os.getuid() or stat.S_IMODE(pipe.stat().st_mode)!=0o700):
        raise ValueError('dedicated owner-only MPS endpoint required')
    def query(cmd):
        return subprocess.check_output(['nvidia-cuda-mps-control'],input=cmd+'\n',text=True,timeout=8).strip()
    def smi(arg):
        return subprocess.check_output(['nvidia-smi','-i',gpu,arg,'--format=csv,noheader,nounits'],text=True,timeout=8).strip()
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
                pipe=str(pipe),pipe_inode=pipe.stat().st_ino,processes=processes,
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def packet(sock,pid):
    value,aux,flags,_=sock.recvmsg(160,socket.CMSG_SPACE(12))
    creds=[struct.unpack('3i',v) for lev,typ,v in aux if lev==socket.SOL_SOCKET and typ==socket.SCM_CREDENTIALS]
    if not value or flags or len(creds)!=1 or creds[0][:2]!=(pid,os.getuid()):raise ValueError('wrong kernel sender or incomplete packet')
    return value.decode('ascii'),creds[0][0]


def capture(cmd,request,gpu,mode,pre,out,raw,phase):
    # Same parent records the live token pipe and checks the private kernel-authenticated side channel.
    if mode not in ('identity','cap'):raise ValueError('unknown witness mode')
    if mode=='cap':
        native_only(platform.system(),platform.release())
        if pre is None or pre['gpu']!=gpu:raise ValueError('private MPS preflight missing')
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
                                if not os.path.samefile(raw['live_exe'],cmd[0]):raise ValueError('unexpected live worker executable')
                                raw['live_scope']=Path(f'/proc/{proc.pid}/cgroup').read_text().strip()
                                if raw['live_scope']!=Path('/proc/self/cgroup').read_text().strip():
                                    raise ValueError('child outside measured cgroup')
                                if mode=='cap':
                                    flag=next((f for f in ('--client-library','--client-witness') if f in cmd),None)
                                    lib=Path(cmd[cmd.index(flag)+1]) if flag else Path(cmd[0]).parent/'libclient.so'
                                    witness_mapping(Path(f'/proc/{proc.pid}/maps').read_text().splitlines(),lib)
                                    raw['mapped_witness']=sha256_file(lib)
                                    if raw['mapped_witness']!=raw.get('client_lib',raw.get('client_library_sha256')):
                                        raise ValueError('live CUDA witness differs from prelaunch library')
                                    post=snapshot(gpu,proc.pid)
                                    if any(pre[k]!=post[k] for k in ('boot','server','start','pipe','pipe_inode','limit','gpu')):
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
