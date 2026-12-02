"""Stdlib-only supervisor inside the tight group, without reference outputs."""
import argparse,hashlib,json,os,resource,subprocess,time
from pathlib import Path

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def observe_start(cmd,data,out,log):
    """Poll first warm-up only. Child still writes directly to its ordinary log."""
    marks={};start=time.monotonic_ns();pending=b''
    with log.open('rb') as reader,subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=out,stderr=out) as p:
        try:
            p.stdin.write(data);p.stdin.close()
            while 'first_prediction' not in marks:
                block=reader.read(65536);now=time.monotonic_ns()
                lines=(pending+block).split(b'\n');pending=lines.pop()
                for line in lines:
                    for prefix,key in ((b'GNCERT ','table_ready'),(b'GXPROBE ','probe'),
                                       (b'GNFEED 0 0 ','first_position'),(b'GNFEED 0 15 ','first_prediction')):
                        if line.startswith(prefix):marks.setdefault(key,now)
                if not block and p.poll() is not None:break
                if now-start>420_000_000_000:raise TimeoutError('first native token')
                if 'first_prediction' not in marks:time.sleep(.01)
            rc=p.wait(timeout=max(.01,420-(time.monotonic_ns()-start)/1e9))
        except BaseException:
            p.kill();p.wait();raise
    return start,time.monotonic_ns(),rc,marks

def workload(path,pin,pairs,*,positions=7,prompt_only=False,long_panel=False):
    if positions not in (7,32,64):raise ValueError("unsupported history length")
    if long_panel and positions!=64:raise ValueError("long panel requires 64 positions")
    if positions==64 and (not prompt_only or pairs!=(5 if long_panel else 1)):raise ValueError("wrong 64-position panel")
    if prompt_only and positions not in (32,64):raise ValueError("unsupported prompt geometry")
    if path.stat().st_size>2048 or digest(path)!=pin:raise ValueError("unsealed ID stream")
    data=path.read_bytes()
    rows=[list(map(int,line.split())) for line in data.splitlines()]
    if len(rows)!=2*pairs or not all(len(row)==(16 if prompt_only else positions) and all(0<=t<49152 for t in row) for row in rows):
        raise ValueError("invalid ID stream")
    if data!=b"".join((" ".join(map(str,row))+"\n").encode() for row in rows):raise ValueError("noncanonical IDs")
    return data

def feed_history(prompts,log,steps,vocab):
    """Recover what the binary consumed, never supply or infer an oracle continuation."""
    rows=[list(map(int,line.split())) for line in prompts.splitlines()]
    events=[list(map(int,line.split()[1:])) for line in log if line.startswith("GNFEED ")]
    if not rows or len(events)!=len(rows)*steps:raise ValueError("incomplete native feedback")
    full=[];choices=[]
    for i,row in enumerate(rows):
        if not 0<len(row)<steps:raise ValueError("not a prompt")
        used=[];pred=[]
        for pos in range(steps):
            req,t,token,nxt=events[i*steps+pos]
            if ((req,t)!=(i,pos) or token!=(row[pos] if pos<len(row) else pred[-1])
                    or not 0<=token<vocab or not 0<=nxt<vocab):raise ValueError("invalid feedback chain")
            used.append(token);pred.append(nxt)
        full.append(" ".join(map(str,used))+"\n");choices.append(pred)
    return "".join(full).encode(),choices

def run(a):
    rel=next(s[3:] for s in Path("/proc/self/cgroup").read_text().splitlines() if s.startswith("0::"))
    cg=Path("/sys/fs/cgroup")/rel.lstrip("/")
    if (not cg.name.startswith("run-") or int((cg/"memory.max").read_text())!=a.host<<20 or
            int((cg/"memory.swap.max").read_text())!=0 or digest(a.exe)!=a.pin or
            os.environ["CUDA_VISIBLE_DEVICES"]!="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"):
        raise ValueError("unqualified worker")
    if (a.capture/"oracle.npz").exists() or (a.capture/"capture.json").exists():raise ValueError("oracle visible")
    log=a.out/"native.log";scores=a.out/"scores.bin";io=a.out/"io.txt"
    if scores.exists() or io.exists():raise ValueError("not a fresh directory")
    with (a.out/"scope.json").open("x") as f:
        json.dump(dict(group=cg.name,host_cap=a.host<<20,swap=0,exe=a.pin),f,sort_keys=True)
    cmd=[a.exe,a.capture/"inventory.txt",a.pack]
    if a.reset_only and not a.shared:raise ValueError("reset policy needs full-model KV")
    if a.slots and (a.reset_only or not a.shared):raise ValueError("cache experiment needs native always-refine")
    if a.pairs!=1 and not a.slots:raise ValueError("clock needs cache-capable worker")
    if bool(a.histories)!=bool(a.history_sha) or (a.histories and not a.slots):raise ValueError("invalid workload arguments")
    if a.layout and not a.histories:raise ValueError("layout comparison requires sealed workload")
    if a.positions in (32,64) and not a.layout:raise ValueError("extended worker requires explicit layout and sealed IDs")
    cert=getattr(a,'frame_cert',None);pre=time.monotonic_ns()
    ahead=getattr(a,'read_ahead',False)
    compact=a.layout=='compact'
    if compact:
        path=a.capture/'compact.idx'
        if (not a.prompt_only or a.positions!=64 or not getattr(a,'long_panel',False) or cert or
                digest(path)!='e3dfb953698fa4e9d248fc7c14ffb6e526995ebba515174b5e32a52e8558a63b'):
            raise ValueError('unsupported compact service or catalog')
        cmd[1]=path
    if ahead and not compact and (not cert or not a.prompt_only or a.layout!="paired"):
        raise ValueError("read-ahead requires the certified prompt-only worker")
    if cert and (not a.prompt_only or a.layout!='paired' or
                 digest(cert)!='c9ca197ff0466c68a4aaf4d40142b8867a1418017041a9e3b2b89700c9fc76d3'):
        raise ValueError("uncertified paired input")
    cert_check_ns=time.monotonic_ns()-pre if cert else 0
    if a.layout=="paired" and not a.prompt_only:raise ValueError("paired layout requires prompt-only mode")
    long_panel=getattr(a,"long_panel",False)
    if long_panel and a.positions!=64:raise ValueError("unsupported long panel")
    if a.positions==64 and (not a.prompt_only or not (cert or compact) or (ahead and not long_panel) or
                            a.pairs!=(5 if long_panel else 1)):raise ValueError("unsupported pilot")
    gap=getattr(a,'gap_arm',None)
    if gap and (not a.prompt_only or (a.positions,a.pairs,a.host,a.layout)!=(32,1,384,'extents')
                or not a.shared or not a.slots or not a.histories or cert or ahead or long_panel):
        raise ValueError("unsupported gap geometry")
    if a.prompt_only and not gap and ((a.positions,a.pairs) not in ((32,5),(64,1),(64,5)) or a.layout not in ("extents","paired","compact") or not a.histories):
        raise ValueError("unsupported prompt-only gate")
    if a.prompt_only:
        ctx=a.histories.parent.parent
        if any((ctx/p).exists() for p in ("oracle","input/prompts.json","compact-v1")):
            raise ValueError("prompt-only worker can see prior histories or outputs")
    data=None
    if a.shared:
        if any((a.capture/k).exists() for k in ("inputs.u16","routers.u16")):
            raise ValueError("captured activations visible to full model")
        cmd.extend((a.shared,a.out))
        if a.reset_only:cmd.append("--reset-only")
        data=b"1318 4253 28089 821 225 35 34\n16016 3741 20573 1412 322 13587 438\n"
        if a.slots:
            if a.prompt_only:mode="--generate-certified" if cert else "--generate-"+a.layout
            else:mode={None:"--prefix-cache","stages":"--stage-io","extents":"--extent-io"}[a.layout]
            if ahead:mode="--generate-compact-ahead" if compact else "--generate-certified-ahead"
            if gap:mode="--generate-gap"
            slot_pin=digest(a.slots);cmd.extend((mode,a.slots,slot_pin,str(a.pairs)))
            if gap:cmd.append(gap)
            if cert:cmd.append(cert)
            rows=data.splitlines(keepends=True)
            data=b"".join(line for rep in range(a.pairs) for line in (rows[::-1] if rep%2 else rows))
            if a.histories:data=workload(a.histories,a.history_sha,a.pairs,positions=a.positions,prompt_only=a.prompt_only,long_panel=long_panel)
    else:
        bc=getattr(a,'boundary_cert',None)
        if bc:
            if a.host!=384 or digest(bc)!='c9ca197ff0466c68a4aaf4d40142b8867a1418017041a9e3b2b89700c9fc76d3':
                raise ValueError('unqualified boundary certificate')
            cmd.insert(1,'--two-ready')
        cmd.extend((a.capture/"inputs.u16",a.capture/"routers.u16"))
        if bc:cmd.append(bc)
        cmd.extend((scores,io))
    with log.open("xb") as f:
        marks=None
        if getattr(a,'observe_start',False):
            if not a.prompt_only or a.layout!='paired':raise ValueError('wrong startup observation')
            started,stopped,rc,marks=observe_start(cmd,data,f,log)
        else:
            started=time.monotonic_ns()
            rc=subprocess.run(cmd,input=data,stdout=f,stderr=f,timeout=420).returncode
            stopped=time.monotonic_ns()
    result=dict(group=cg.name,host_cap=a.host<<20,swap=0,peak=int((cg/"memory.peak").read_text()),
                events=(cg/"memory.events").read_text(),rc=rc,exe=a.pin,log=digest(log),
                child_blocks=resource.getrusage(resource.RUSAGE_CHILDREN).ru_inblock,
                scores=digest(scores) if scores.exists() else None,io=digest(io) if io.exists() else None)
    if marks is not None:result.update(startup=marks,supervisor_table_ns=cert_check_ns)
    if getattr(a,'boundary_cert',None):result['boundary_cert']=digest(a.boundary_cert)
    if a.shared:
        result["inputs"]=data.decode().splitlines()
        result["routes"]=digest(a.out/"routes.bin") if (a.out/"routes.bin").is_file() else None
        result["debug"]="HARPQ_FULL_DEBUG" in os.environ
        if a.reset_only:result["policy"]="reset"
        if a.slots:result.update(policy="prefix-cache",map_sha=slot_pin,pairs=a.pairs)
        if a.histories:result.update(history_sha=a.history_sha,interval_ns=[started,stopped])
        if a.prompt_only and not rc:
            actual,_=feed_history(data,log.read_text().splitlines(),a.positions,49152)
            result.update(input_mode="prompt-only-native",prompt_sha=a.history_sha,
                          inputs=actual.decode().splitlines(),history_sha=hashlib.sha256(actual).hexdigest())
        if a.layout:result["layout"]=a.layout
        if gap:result['gap_arm']=gap
        if cert:result['frame_certificate_sha256']=digest(cert)
        if compact:result['compact_catalog_sha256']=digest(a.capture/'compact.idx')
        if ahead:result['read_ahead']=True
        if a.positions in (32,64):result["positions"]=a.positions
    path=a.out/"period.json"
    with path.open("x") as f:json.dump(result,f,sort_keys=True)
    print(digest(path),result["rc"],result["peak"],flush=True)
    if rc:raise SystemExit(1)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("exe","capture","pack","out"):p.add_argument(k,type=Path)
    p.add_argument("pin");p.add_argument("--shared",type=Path);p.add_argument("--reset-only",action="store_true")
    p.add_argument("--slots",type=Path);p.add_argument("--pairs",type=int,choices=(1,5),default=1)
    p.add_argument("--histories",type=Path);p.add_argument("--history-sha")
    p.add_argument("--prompt-only",action="store_true")
    p.add_argument("--gap-arm",choices=("intact","early","late"))
    p.add_argument("--long-panel",action="store_true")
    p.add_argument("--frame-cert",type=Path)
    p.add_argument("--read-ahead",action="store_true")
    p.add_argument("--boundary-cert",type=Path)
    p.add_argument("--observe-start",action="store_true")
    p.add_argument("--layout",choices=("stages","extents","paired","compact"))
    p.add_argument("--positions",type=int,choices=(7,32,64),default=7)
    p.add_argument("--host",type=int,choices=(224,384,1536),default=384);run(p.parse_args())
