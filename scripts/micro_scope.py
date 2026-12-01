"""The witness shares the child cgroup; record rc and counters even if the child is killed."""
import json
from pathlib import Path
import subprocess
import sys
import time
from budget_scope import cgroup
from harpq.qsmall import attempt_status

def observe(argv,request,pair=None):
    if '--delay-second' in argv:
        from harpq.mc1_delayed import observe as observe_late
        if pair not in ('paired','serial') or '--mc1-down-kernel' not in argv:raise ValueError('unregistered late worker')
        return observe_late(argv,request,pair,mixed='--mixed-position' in argv)
    from harpq.anchor_wire import score_events
    raw=dict(request=request,launch=time.monotonic_ns(),events=[])
    with subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        proc.stdin.write(request.encode("ascii"));proc.stdin.close()
        for line in proc.stdout:
            received=time.monotonic_ns()
            if len(raw["events"])>32 or len(line)>256 or not line.endswith(b"\n"):
                proc.kill();raise ValueError("invalid stream framing")
            raw["events"].append([line.decode("ascii").rstrip("\n"),received])
        raw["rc"]=proc.wait()
    if not raw["rc"]:
        try:
            if pair:
                from harpq.two_ready import event_clock
                raw["scores"]=event_clock(request,raw["events"],pair,raw["launch"],
                                          horizon=4 if '--mc1-down-kernel' in argv else 16)
            else:raw["scores"]=score_events(raw["launch"],raw["events"],request,"own")
        except ValueError as e:raw["observation_error"]=str(e)
    return raw

def observe_client(argv,request,gib,out,mode,library,seal,fixture=None,fixture_seal=None,
                   profile_path=None,profile_sha=None):
    import os
    import platform
    from anchor_live_client import capture,snapshot
    from harpq.integrity import sha256_file
    from harpq.micro_client import candidate_receipt
    from harpq.mixtral_wsl import full_gpu
    gpu=full_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    raw=dict(mode=mode,gpu=gpu,kernel=platform.release(),events=[],request=request,
             horizon=4,command=list(map(str,argv)),client_cap_mib=None)
    try:
        if sha256_file(library)!=seal:raise ValueError('unregistered client witness binary')
        raw['client_library_sha256']=seal
        raw['executable_sha256']=sha256_file(Path(argv[0]))
        raw['pre']=snapshot(gpu) if mode=='cap' else None
        if profile_path is not None:
            from harpq.micro_native_pair import bind_client,check_server,load_profile
            spec=load_profile(Path(profile_path),profile_sha)
            if mode!='cap' or (seal,fixture_seal)!=(spec['witness'],spec['harp_seal']):
                raise ValueError('wrong native HARP fixture or witness')
            check_server(spec,raw['pre'],raw['kernel'])
            raw['native_profile_sha256']=profile_sha
        if fixture is not None:
            from micro_cold_scope import qualify
            raw['cold']=qualify(fixture,fixture_seal,argv)
            raw['cold_observed_ns']=time.monotonic_ns()
        capture(argv,request,gpu,mode,raw['pre'],out,raw,lambda *_:None)
        if raw['rc']:raise ValueError('model process did not finish')
        if profile_path is not None:bind_client(spec,raw,'harp')
        raw['candidate']=candidate_receipt(raw,json.loads((out/'result.json').read_text()),gib,seal)
    except Exception as error:
        raw['error']=str(error)
    return raw


def supervise(gib,out,argv,*,wire=False,client=None,teacher=False,pair=None):
    cg=cgroup(gib)
    def save(name,r):
        with (out/name).open("x") as f:json.dump(r,f,sort_keys=True)
    def events():
        return {k:int(v) for k,v in (x.split() for x in (cg/"memory.events").read_text().splitlines())}
    initial=events()
    begin=dict(scope=cg.name,begin=time.monotonic_ns(),cap=int((cg/"memory.max").read_text()),
               swap=int((cg/"memory.swap.max").read_text()))
    save("scope-start.json",dict(**begin,events=initial))
    if client:
        proof=observe_client(argv,sys.stdin.read(2048),gib,out,*client)
        save("client.json",proof);rc=proof.get('rc',1) or int('error' in proof)
    elif wire or pair:
        observation=observe(argv,sys.stdin.read(2048),pair)
        save("stream.json",observation);rc=observation["rc"] or int("observation_error" in observation)
    else:rc=subprocess.run(argv,stdin=None if teacher else subprocess.DEVNULL).returncode
    delta={k:v-initial[k] for k,v in events().items()}
    save("scope-end.json",dict(**begin,end=time.monotonic_ns(),rc=rc,peak=int((cg/"memory.peak").read_text()),
                              events=delta,status=attempt_status(rc,delta)))
    return int(rc!=0)

if __name__=="__main__":
    wire=sys.argv[3]=="--wire"
    teacher=sys.argv[3]=="--teacher64"
    pair=sys.argv[4] if sys.argv[3]=="--two-ready" else None
    lengths={'--client':3,'--cold-client':5,'--native-cold-client':7}
    client=sys.argv[4:4+lengths[sys.argv[3]]] if sys.argv[3] in lengths else None
    sys.exit(supervise(int(sys.argv[1]),Path(sys.argv[2]),sys.argv[4+len(client) if client else 5 if pair else 4 if wire or teacher else 3:],
                       wire=wire,client=client,teacher=teacher,pair=pair))
