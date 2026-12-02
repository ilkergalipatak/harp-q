"""Run the frozen two-prompt Granite pilot on WSL GPU 0, outside the sealed worker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from granite_native_period import digest, workload
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask

GPU = "GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
PROMPTS = "360a1c823ce923457190011b9ef7d599e80519c1e8a99290c6e8244d346ef7e8"
REFERENCE = "18acd2b2b5b35d4dafd3b471038084a628775140db82a1df6386254a34831a8b"


def freeze(old):
    full = workload(old/"prompts-0.txt", PROMPTS, 5, positions=32, prompt_only=True)
    return b"".join(full.splitlines(keepends=True)[2:4])


def run(root, gn, study, exe_pin, arm):
    old = gn/"context32-v1/self-feed-v1"
    data = freeze(old)
    if digest(old/"wide/w0/period.json") != REFERENCE:
        raise ValueError("wrong intact baseline")
    exe = study/"build/native/cuda/harpq_granite_full"
    period = study/"src/scripts/granite_native_period.py"
    slots = gn/"small-cache-v1/maps/frequency2.slots"
    if digest(exe) != exe_pin or digest(slots) != "a9d97b6d478887148fd49f6c279df4dd9cd2b216b4c4e972680b0f427a39e7ae":
        raise ValueError("wrong worker or placement")
    flags = ["--prompt-only","--gap-arm",arm]
    if arm.startswith("matched-"):
        src = study/arm.removeprefix("matched-")/"period.json"
        r = json.loads(src.read_bytes())
        if r["rc"] or r["gap_arm"] != arm[8:] or r["prompt_sha"] != sha256(data).hexdigest():
            raise ValueError("unqualified source history")
        data = ("\n".join(r["inputs"])+"\n").encode()
        if sha256(data).hexdigest() != r["history_sha"]:
            raise ValueError("source history seal")
        flags = []
    inp = study/"input"
    inp.mkdir(exist_ok=True)
    ids = inp/(arm+".txt")
    out = study/arm
    pack = gn/"coalesced-v1/bundle"
    shared = gn/"full-v1/shared"
    binding = []
    for path in [root/"lib", exe, period, gn/"capture/inventory.txt", shared, pack, slots, ids]:
        binding += ["--ro-bind",path,path]
    cmd = ["systemd-run","--user","--quiet","--scope","-p","MemoryMax=384M","-p","MemorySwapMax=0",
           "--","bwrap","--unshare-net","--ro-bind","/","/","--dev-bind","/dev","/dev","--proc","/proc",
           "--tmpfs",root,*binding,"--bind",out,out,"--chdir",out,"--tmpfs","/tmp","--setenv","TMPDIR","/tmp",
           "--setenv","PYTHONPATH","","/usr/bin/python3",period,exe,gn/"capture",pack,out,exe_pin,
           "--shared",shared,"--slots",slots,"--pairs","1","--histories",ids,"--history-sha",sha256(data).hexdigest(),
           "--layout","extents","--host","384","--positions","32",*flags]
    with gpu_lock(GPU):
        idle = check_idle(GPU)
        verify_cuda_mask(GPU)
        out.mkdir()
        with ids.open("xb") as f:
            f.write(data)
        with (study/(arm+"-admission.json")).open("x") as f:
            json.dump(dict(gpu=GPU, idle=idle, boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                           exe=exe_pin, supervisor=digest(period)),f,sort_keys=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","gn","study"):
        p.add_argument(key,type=Path)
    p.add_argument("exe_pin")
    p.add_argument("arm",choices=("intact","early","late","matched-early","matched-late"))
    a=p.parse_args()
    run(a.root,a.gn,a.study,a.exe_pin,a.arm)
