"""One offline 4-GiB, no-swap job; fit and development panels never share a mount."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file
from harpq.qswap import PINS
from harpq.qconfirm import chunk_pin


def launch(a):
    chunk=getattr(a,"chunk",None)
    second=getattr(a,"second_seal",None)
    hybrid=getattr(a,"hybrid_q4",False)
    split=a.job in ('prompt-choice','prompt-score')
    cohort=getattr(a,'prompt_cohort','dev')
    if cohort!='dev' and not split:raise ValueError('first-chunk replication only on the split worker')
    proof=getattr(a,'prefix_proof',None)
    if (a.job=='prompt-score')!=bool(proof):raise ValueError('scoring requires the sealed prefix decision')
    if proof and sha256_file(a.study/'prompt-choice/result.json')!=proof:raise ValueError('prefix report changed')
    if hybrid and (a.job!="external" or chunk is None):raise ValueError("hybrid Q4 requires a locked chunk")
    if second is not None and chunk is None:raise ValueError("second-source worker needs a sealed chunk")
    if chunk is not None and a.job not in ("external","micro"):raise ValueError("no training on confirmation IDs")
    out=a.study/(a.job if chunk is None else f"{a.job}-{chunk}");out.mkdir(mode=0o700);tmp=out/"tmp";tmp.mkdir(mode=0o700)
    src=a.study/"src";maps=a.lang/"fit/maps.npz";fit=a.study/"probe/result.json"
    if chunk is not None:
        seal=a.study/"panels/seal.json";pin=chunk_pin(seal,chunk,second)
        panel=seal.parent/f"chunk-{chunk}.npy";fitpin="none";extra=[]
    elif split:
        from harpq.physical_cohort import prompt_pins
        full,view,_=prompt_pins(cohort)
        prefix=a.job=='prompt-choice';panel=a.study/'micro-panels'/('prefix.npy' if prefix else 'dev.npy')
        pin=view if prefix else full;fitpin="none";extra=[]
    elif a.job=="probe":
        panel=a.swap/"panels/fit.npy";pin=PINS["fit"];fitpin="none";extra=[]
    elif a.job in ("micro","external"):
        if len(a.panel_pin)!=64:raise ValueError("explicit confirmation-panel pin required")
        panel=a.study/"micro-panels/dev.npy";pin=a.panel_pin;fitpin="none";extra=[]
    else:
        if len(a.fit_pin)!=64 or len(a.panel_pin)!=64:raise ValueError("explicit input pins required")
        panel=a.study/"panels/dev.npy";pin=a.panel_pin;fitpin=a.fit_pin;extra=[fit]
    cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
         "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",a.parent]
    if second is not None or hybrid or split:cmd.append("--unshare-net")
    paths=[src,Path(sys.prefix),a.parent/"lib",panel]
    if a.job=="external":
        exe=a.external/"score-control";gguf=a.external/"gguf-exact/mistral-q4_k_m.gguf"
        paths+=[exe,gguf,a.external/"llama-build/bin"]
        if chunk is not None:paths.append(seal)
    else:paths+=[a.model,a.packs,a.crc,maps,*extra]
    for path in paths:
        cmd+=["--ro-bind",path,path]
    for path in (out,Path.home()/".cache/harpq-gpu-locks"):cmd+=["--bind",path,path]
    worker=(["scripts/qlayer_external.py",panel,exe,gguf,out] if a.job=="external" else
            ["scripts/qlayer_model.py",a.job,panel,a.model,a.packs,a.crc,maps,fit,pin,fitpin,out])
    if chunk is not None and a.job=="external":
        worker+=["--seal",seal,"--chunk",str(chunk)]
        if hybrid:worker+=["--hybrid-q4"]
        if second is not None:worker+=["--second-seal",second]
    if proof:worker+=['--prefix-proof',proof]
    if split:worker+=['--prompt-cohort',cohort]
    cmd+=["--chdir",src,"--",sys.executable,"-u",*worker]
    with (out/"log").open("x") as f:
        ret=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                           env=dict(os.environ,TMPDIR=str(tmp)),timeout=3600)
    if ret.returncode:raise RuntimeError((out/"log").read_text()[-2000:])
    print(out.name,sha256_file(out/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("job",choices=("probe","screen","micro","external","prompt-choice","prompt-score"))
    p.add_argument('--prefix-proof',help='SHA-256 of the finished decision report; never mounted into scoring')
    p.add_argument('--prompt-cohort',choices=('dev','wiki','play'),default='dev')
    for k in ("parent","study","swap","lang","model","packs","crc"):p.add_argument(k,type=Path)
    p.add_argument("--fit-pin",default="");p.add_argument("--panel-pin",default="");p.add_argument("--external",type=Path)
    p.add_argument("--chunk",type=int,choices=range(8))
    p.add_argument("--second-seal",help="independent pre-score SHA-256 for the registered second source")
    p.add_argument("--hybrid-q4",action="store_true",help="14/33 layer quality sensitivity in a separate study")
    launch(p.parse_args())
