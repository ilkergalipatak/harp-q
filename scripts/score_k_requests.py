"""Independent llama.cpp emissions and incremental full score replay on the emitted histories."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from audit_k_tail import GGUF, EXECUTABLE, GPU
from harpq import mixtral_wsl as wsl
from harpq.anchor_wire import encode_request, score_events
from harpq.integrity import sha256_file
from harpq.k_requests import PANEL, SEAL, WIRE
from harpq.lazy_experts import bound_bytes
from measure_anchor_wire import capture


def run(a):
    q = a.study
    if ([sha256_file(x) for x in (a.wire,a.scorer,a.gguf)] != [WIRE,EXECUTABLE,GGUF] or
            json.loads(bound_bytes(q/"panel/seal.json",SEAL,65536))["ids"] != PANEL or
            sha256_file(q/"panel/ids.npy") != PANEL):
        raise ValueError("wrong external control or panel")
    ids = np.load(q/"panel/ids.npy",allow_pickle=False)
    root = q/"external"
    root.mkdir(mode=0o700)
    for i, row in enumerate(ids.tolist()):
        for mode in ("common","own"):
            out = root/f"r{i}-{mode}"
            out.mkdir(mode=0o700)
            request = encode_request(row,8,mode)
            with wsl.gpu_lock(GPU):
                idle = wsl.check_idle(GPU)
                wsl.verify_cuda_mask(GPU)
                with (out/"emit.log").open("xb") as err:
                    start,events,code = capture([a.wire,a.gguf,"14","16","0","--wire-"+mode], request, err)
                if code:
                    raise RuntimeError(f"external stream failed ({code})")
                stream = score_events(start,events,request,mode)
                n = len(stream["tokens"])
                sent = [n,*row[:16],*stream["last_inputs"][1:]]
                with (out/"score.log").open("xb") as err:
                    raw = subprocess.check_output([a.scorer,a.gguf,"14","quality-stream32"],
                              input=" ".join(map(str,sent)).encode("ascii"),stderr=err,timeout=180)
            mat = np.frombuffer(raw,"<f4").reshape(n,32000)
            if not np.isfinite(mat).all() or mat.argmax(1).tolist() != stream["tokens"]:
                raise ValueError("independent emission/score replay disagrees")
            dest = out/"scores.npy"
            with dest.open("xb") as f:
                np.save(f,mat,allow_pickle=False)
            receipt = dict(wire=WIRE,scorer=EXECUTABLE,gguf=GGUF,start=start,events=events,
                           request=request,mode=mode,gpu=GPU,idle=idle,stream=stream,scores=sha256_file(dest),
                           logs=[sha256_file(out/(k+".log")) for k in ("emit","score")])
            with (out/"run.json").open("x") as f:
                json.dump(receipt,f,sort_keys=True,allow_nan=False)
            print("DONE",out.name,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("study","gguf","wire","scorer"):
        p.add_argument(n,type=Path)
    run(p.parse_args())
