"""One isolated native Q4 clock. No weights other than this period's private GGUF."""
import argparse
import json
import mmap
import os
from pathlib import Path
import stat
import subprocess

from budget_scope import cold_private,save
from granite_q4_control import Q4,GPU,LIBS,INPUTS,require
from harpq.granite_pressure import envelope,inspect_log
from harpq.integrity import sha256_file

SEAL="e6d5d781ee5fed622005a32b07a0d69a3daa7b28b845b1a01ad6aab88d907213"
QUALITY="82857024e52e2d2074853321b8d5698182f9ca7b8ab1eff1a8a4ceaaeb14a925"
FIXED="b2ad1613605fbcef0225589bb8b94af673e6f356f336daa7cc32ba1af2f9a119"
BIN={640:"fe661e4ffbc67cb017a697c7b8decb9ad869aeaac08f666537dd09f3928a49d8",
     320:"0d59052a97c07f2c8c8b9e7ee578f36b2d95cd36d5317453c2f0a93e49d0902c"}


def kv(path):
    return {k:int(v) for k,v in (line.split() for line in path.read_text().splitlines())}


def run(a):
    host,gpu=envelope(a.period,820105216)
    rel=next(s[3:] for s in Path("/proc/self/cgroup").read_text().splitlines() if s.startswith("0::"))
    cg=Path("/sys/fs/cgroup")/rel.lstrip("/")
    require(cg.name.startswith("run-") and int((cg/"memory.max").read_text())==host<<20 and
            int((cg/"memory.swap.max").read_text())==0 and os.environ["CUDA_VISIBLE_DEVICES"]==GPU,"wrong scope")
    require(sha256_file(a.exe)==BIN[gpu] and all(sha256_file(a.libs/k)==v for k,v in LIBS.items()),"wrong worker")
    path=a.out/"private.gguf";st=path.stat()
    require(not path.is_symlink() and stat.S_ISREG(st.st_mode) and st.st_size==821840768 and
            st.st_nlink==1 and a.out.stat().st_mode&0o077==0 and sha256_file(path)==Q4,"wrong private copy")
    # The last model read (including the hash above) precedes eviction. The
    # successful zero-page mincore check is the barrier before native mmap.
    pages=cold_private(a.out,[path])
    require(pages==(st.st_size+mmap.PAGESIZE-1)//mmap.PAGESIZE,"incomplete cold proof")
    def view():
        return dict(events=kv(cg/"memory.events"),stat=kv(cg/"memory.stat"),
                    current=int((cg/"memory.current").read_text()),peak=int((cg/"memory.peak").read_text()))
    before=view()
    base=dict(period=a.period,group=cg.name,host=host,gpu=gpu,exe=BIN[gpu],model=Q4,
              inode=st.st_ino,dev=st.st_dev,pages=pages,resident=0,bytes=st.st_size,
              pagesize=mmap.PAGESIZE,before=before,uuid=GPU)
    save(a.out/"cold.json",base)
    log=a.out/"clock.log";scores=a.out/"fixed.bin"
    with scores.open("xb") as o,log.open("xb") as e:
        result=subprocess.run([a.exe,path,"4","clock"],stdout=o,stderr=e,input=" ".join(
            str(t) for row in INPUTS for t in row).encode(),env={**os.environ,"GX_GROUP":str(cg)},timeout=480)
    after=view();lines=log.read_text()
    report=dict(cold=sha256_file(a.out/"cold.json"),rc=result.returncode,after=after,log=sha256_file(log),fixed=sha256_file(scores))
    if result.returncode==0:
        require(report["fixed"]==FIXED and "offloaded 4/25 layers to GPU" in lines,"wrong placement or scores")
        report["measured"]=inspect_log(lines,gpu)
    else:
        # Only an independently witnessed allocation failure is a scientific outcome.
        require(after["events"]["oom_kill"]>before["events"]["oom_kill"] or
                ("failed to allocate CUDA0 buffer" in lines and "GXBUDGET " in lines),"worker failed without admission evidence")
    save(a.out/"period.json",report);print(sha256_file(a.out/"period.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("period",type=int,choices=range(4))
    for key in ("exe","libs","out"):p.add_argument(key,type=Path)
    run(p.parse_args())
