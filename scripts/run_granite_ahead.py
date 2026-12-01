"""Physical batch-one selected-read-ahead study, with a separate clock admission."""
import argparse,json,os,subprocess
from pathlib import Path
from audit_granite_cert import PASS
from audit_marian_bands import GPU,read,require
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle,gpu_lock,verify_cuda_mask

EXE={"tight":"bb761e21e17c7d8067ed78b41cf85ad8354139a1fb9de32e3722bef6245f2ad0",
     "wide":"a3ea79bf4b468ce419b50143cbbf0bc5c63de28447f78c6e3db85f0fa1e50fba"}
def jobs(clock):
    for b in EXE:
        for i in (range(4) if clock else [None]):
            serial=clock and ((i in (0,3))==(b=="tight"))
            yield b,"serial" if serial else "ahead","q" if i is None else f"p{i}"

def run(root,ctx,qpin,pilot_pin=None):
    wave=int(pilot_pin is not None)
    src=Path(__file__).resolve().parents[1]
    d=ctx/("selected-read-ahead-repeat-v1" if wave else "selected-read-ahead-v1");clock=qpin is not None
    require(os.environ["CUDA_VISIBLE_DEVICES"]==GPU and
            all((d/f"control-{a}-v2.log").read_text()==PASS for a in ("ahead","serial")),"GPU or controls")
    if wave:
        from audit_granite_ahead import pilot_end
        pilot_end(ctx,pilot_pin)
    if clock:
        from audit_granite_ahead import audit
        q=read(d/"qualification.json",qpin)
        require(q==audit(ctx,d,q["ledger"],pilot_pin=pilot_pin),"qualification replay")
    seals=[]
    with gpu_lock(GPU):
        for b,arm,period in jobs(clock):
            exe=d/b/"build/native/cuda/harpq_granite_full";require(sha256_file(exe)==EXE[b],"wrong binary")
            idle=check_idle(GPU);verify_cuda_mask(GPU);tag=f"{period}-{arm}"
            adm=d/b/(tag+"-idle.json")
            with adm.open("x") as f:json.dump(idle,f,sort_keys=True)
            subprocess.run(["bash",src/"scripts/run_granite_layout.sh",root,src,ctx.parent,b,
                            "selected-ahead32",EXE[b],arm,str(wave),period],check=True)
            for p in (adm,d/b/tag/"period.json"):seals.append(f"{sha256_file(p)}  {p.relative_to(d)}")
            print(b,tag,"finished",flush=True)
    with (d/("clock.sha256" if clock else "qualification.sha256")).open("x") as f:
        print(*seals,sep="\n",file=f)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("context",type=Path)
    p.add_argument("--clock",metavar="QUALIFICATION_SHA")
    p.add_argument("--pilot",help="verified primary final SHA, only for disjoint wave 1")
    a=p.parse_args();run(a.root,a.context,a.clock,a.pilot)
