"""Four fresh WSL host scopes per order, only seven weight frames visible. No GPU timings.

Before measuring: all intermediate vectors must pass .002 absolute + .002 relative vs the
captured model. Native results must be bit-identical across admission modes. Guest direct bytes
must match the seven frames exactly once or seven times. To consider a full client: ready and
retained native arms must each save >=10% vs split on the last six steps for every paired
history/order; incremental admission cost must be repaid within this seven-use horizon.
"""
import argparse
from pathlib import Path
import subprocess
import sys
from harpq.integrity import sha256_file
from k_ffn_graph_bench import PINS, KEYS, MODES, MANIFEST
from audit_k_tail import bounded, need

PARENT="cd10c46e5f9417612a9efab5317d09e64ee129a4474ce22fbdbc3368ad6d0bea"
GRAPH="65cbda40c99474a5b42637fd7b64bc0780a25ff8b46c283107722e256e5f5cb9"


def design():
    # Balanced Latin square: each mode occupies every order slot once per history.
    for rep in range(4):
        for j,h in enumerate(PINS):
            for offset in (0,1,3,2):
                mode=MODES[(rep+j+offset)%4]
                yield f"g{rep}-{h}-{mode}",h,mode


def launch(a):
    r=a.study.parent
    parent=bounded(a.previous/"audit.json",PARENT); index=bounded(a.packs/"manifest.json",MANIFEST)["index"]
    frames=[a.packs/f"{n}.{i}" for n in KEYS for i in range(len(index[n]["size"]))]
    need(len(frames)==7 and sha256_file(a.study/"graph.so")==GRAPH,"changed projection layout or build")
    for h,pin in PINS.items():
        d=a.study/"out"/("capture-"+h)/"packet"
        tag=f"u0-g4-{h}-plain"
        old=a.previous/"out"/tag/"packet"
        ref=bounded(old/"run.json",parent["cases"][tag]["run"])
        import json
        new=json.loads((d/"run.json").read_bytes())
        need(sha256_file(d/"block2.npz")==pin and sha256_file(d/"scores.npy")==sha256_file(old/"scores.npy")
             ==new["scores"]==ref["scores"] and len(new["steps"])==8 and new["slots"]==ref["slots"],
             "not the frozen full-model capture")
        for v,w in zip(new["steps"],ref["steps"],strict=True):
            need(all(v[k]==w[k] for k in ("input","token","kv","traffic","sources","occupied","memory","count")),
                 "capture changed the client")
    runs=a.study/"block-runs";runs.mkdir(mode=0o700)
    for tag,h,mode in design():
        d=runs/tag;d.mkdir(mode=0o700)
        oracle=a.study/"out"/("capture-"+h)/"packet/block2.npz"
        cmd=["systemd-run","--user","--quiet","--scope","-p","MemoryMax=4G","-p","MemorySwapMax=0","--",
             "bwrap","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc","--tmpfs",r]
        for path in (Path(sys.prefix),a.study/"src",r/"lib",a.llama_lib,a.table,a.rows,a.crc,a.study/"graph.so",
                     a.packs/"manifest.json",oracle,*frames):
            cmd+=["--ro-bind",path,path]
        cmd+=["--bind",d,d,"--chdir",a.study/"src","--",sys.executable,"scripts/k_ffn_graph_bench.py",
              a.packs,a.crc,a.rows,a.study/"graph.so",a.table,oracle,GRAPH,h,mode]
        if tag.startswith("g0-") and mode in ("split","ready"):
            cmd+=["--save",d/"sample.npz"]
        with (d/"raw.json").open("x") as f:
            subprocess.run(cmd,stdout=f,stdin=subprocess.DEVNULL,check=True,timeout=120)
        print("DONE",tag,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("study","previous","packs","crc","rows","table","llama_lib"):
        p.add_argument(k,type=Path)
    launch(p.parse_args())
