"""Isolated longer BF16 attention-product screen. A mismatch is a recorded no-go."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from audit_marian_bands import GPU, read, require
from audit_granite_pair import ledger
from harpq.granite_vendor_witness import LATE_SEEDS, cases, compare, summarize_late
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_admission, verify_cuda_mask

BUDGETS=("tight","wide")


def exe(d,b):
    return d/b/"build/native/cuda/harpq_granite_compact_witness"


def run(root,d,seed=None):
    src=Path(__file__).resolve().parent; paths=[]
    def idle(tag):
        p=d/(tag+"-idle.json")
        a=check_idle(GPU);verify_cuda_mask(GPU)
        with p.open("x") as f:json.dump(a,f,sort_keys=True)
        paths.append(p)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")==GPU,"wrong GPU mask")
    with gpu_lock(GPU):
        idle("oracle");gold=d/"golden";gold.mkdir()
        options=[] if seed is None else ["--seed",str(seed)]
        subprocess.run([sys.executable,src/"granite_vendor_oracle.py",gold,"--late64",*options],check=True)
        if seed is not None:
            recipe=d/"recipe.json"
            with recipe.open("x") as f:json.dump(dict(seed=seed,oracle=sha256_file(src/"granite_vendor_oracle.py")),f,sort_keys=True)
            paths.append(recipe)
        paths.extend((gold/"reference",gold/"operands"));operand=sha256_file(gold/"operands")
        for b in BUDGETS:
            binary=exe(d,b);pin=sha256_file(binary);idle(b)
            subprocess.run(["bash",src/"run_granite_vendor_witness.sh",root,d,b,"compact-late64","1",pin,operand],check=True)
            out=d/b/"compact-late64-1";paths.append(binary)
            paths.extend(out/s for s in ("native.log","scope","unit","output"))
    with (d/"receipts.sha256").open("x") as f:
        for p in paths:print(sha256_file(p),"",p.relative_to(d),file=f)


def audit(d,pin,*,portable=False):
    require(sha256_file(d/"receipts.sha256")==pin,"changed ledger")
    seals=ledger(d/"receipts.sha256")
    expected={"golden/reference","golden/operands","oracle-idle.json"}
    if "recipe.json" in seals:expected.add("recipe.json")
    for b in BUDGETS:
        expected.update([b+"-idle.json",str(exe(d,b).relative_to(d))])
        expected.update(f"{b}/compact-late64-1/{s}" for s in ("native.log","scope","unit","output"))
    require(set(seals)==expected,"bad roster")
    for name,h in seals.items():
        if portable and name=="golden/operands":continue  # already verified at GPU host; not needed to compare bits
        require(sha256_file(d/name)==h,"changed "+name)
    for tag in ("oracle","tight","wide"):
        name=tag+"-idle.json";verify_admission(GPU,read(d/name,seals[name]))
    gold=d/"golden/reference";counts=None;workers={};units=set()
    for b,host,cap,old in (("tight",224,288,290611312),("wide",384,320,321282160)):
        out=d/b/"compact-late64-1";log=(out/"native.log").read_text().splitlines()
        def single(tag):
            (row,)=[list(map(int,s.split()[1:])) for s in log if s.startswith(tag+" ")]
            return row
        ballast=old+1572864;peak=ballast+(1<<20)+2*16*64*64+2*2*16*64
        require(single("GXPROBE")==[cap<<20,(cap*5//8)<<20,2] and
                single("GXBUDGET")==[cap<<20,peak,peak,0,0,0],"device guard")
        fill,before,after=single("GNBALLAST");charge,room,delta,number=single("GNDELTA")
        require(charge==fill==ballast and abs(before-after-fill)<(2<<20) and room==(cap<<20)-fill
                and number==264 and delta>0,"missing model-free allocation or products")
        scope=(out/"scope").read_text().splitlines();events=dict(s.split() for s in scope[4:])
        unit=(out/"unit").read_text().strip()
        require(scope[:3]==["rc 0",str(host<<20),"0"] and 0<int(scope[3])<=host<<20 and
                events["oom"]==events["oom_kill"]=="0" and unit not in units and
                unit.startswith("harpq-bmm-"+b+"-compact-late64-1-") and unit.endswith(".scope"),"host scope")
        units.add(unit)
        with gold.open("rb") as ref,(out/"output").open("rb") as got:rows=compare(ref,got,cases(late64=True))
        if counts is None:counts=rows
        require(rows==counts,"different per-case counts across budgets")
        workers[b]=dict(output=seals[str((out/"output").relative_to(d))],host_peak=int(scope[3]),tracked_gpu_peak=peak)
    require(workers["tight"]["output"]==workers["wide"]["output"],"different native output bits")
    return dict(ledger=pin,workers=workers,full_model_test=False,**summarize_late(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="mode",required=True)
    r=s.add_parser("run");r.add_argument("root",type=Path);r.add_argument("study",type=Path)
    r.add_argument("--seed",type=int,choices=LATE_SEEDS)
    a=s.add_parser("audit");a.add_argument("study",type=Path);a.add_argument("pin");a.add_argument("--portable",action="store_true")
    args=p.parse_args()
    if args.mode=="run":run(args.root,args.study,args.seed)
    else:print(json.dumps(audit(args.study,args.pin,portable=args.portable),sort_keys=True,allow_nan=False))
