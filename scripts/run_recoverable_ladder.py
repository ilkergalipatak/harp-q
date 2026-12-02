"""Reproduce a single WSL quality arm in a fresh, input-only GPU-0 scope.

Use 'plans OUT' once, then 'score INPUT GGUF GGML CRC BANK FRACTION PLAN_DIR
COUNT OUTPUT [--holdout-panel PANEL]'. Set the CUDA UUID mask, 4 GiB/no-swap
cgroup and signed mounts as in the study. No resident or latency claim.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.recoverable_ladder import COUNTS, PANEL, SEAL, PHASE_SEAL, masks, phases
from harpq.recoverable_pairs import RECORD, read_pair

FRACTION = "fa417ab0cff9a5d5ad72f2e8f64e7c35dd18716d9918d5a6452439174f3a23ad"


def plans(out, shifted=False):
    out.mkdir(mode=0o700)
    pins = {}
    registered = {1904: phases()[1]} if shifted else masks()
    for n, selected in registered.items():
        p = out / f"{n}.bits"
        with p.open("xb") as f:
            f.write(np.packbits(selected,bitorder="little").tobytes())
        pins[n] = sha256_file(p)
    with (out / "seal.json").open("x") as f:
        json.dump(pins,f,sort_keys=True)
    if sha256_file(out / "seal.json") != (PHASE_SEAL if shifted else SEAL):
        raise ValueError("different ladder")


def score(a):
    import torch
    import score_gguf_control as graph
    from harpq.mistral_packing import native_checksum
    from harpq.conditional_up import CAL_INPUT
    from read_recoverable_pairs import MANIFEST

    pin = CAL_INPUT
    if a.holdout_panel:
        panel = json.loads(bound_bytes(a.holdout_panel,PANEL,65536))
        if a.count != 3024 or a.shifted:
            raise ValueError("only the prespecified 3024-child arm may use these inputs")
        pin = panel["inputs"][a.inputs.name]
    bound_bytes(a.inputs,pin,32768)
    manifest = json.loads(bound_bytes(a.bank / "manifest.json",MANIFEST,4096))["files"]
    def member(name):
        size, digest = manifest[name]
        return bound_bytes(a.bank / name,digest,size)
    index = member("index.bin")
    means = np.frombuffer(member("centers.f32"),"<f4").reshape(32,2,4)
    registered = json.loads(bound_bytes(a.plan_dir / "seal.json",PHASE_SEAL if a.shifted else SEAL,2048))
    wire = bound_bytes(a.plan_dir / f"{a.count}.bits",registered[str(a.count)],448)
    mask = np.unpackbits(np.frombuffer(wire,"u1"),bitorder="little").reshape(32,112).astype(bool)
    if sha256_file(a.fraction) != FRACTION or mask.sum() != a.count:
        raise ValueError("wrong packed decoder or quota")
    crc = native_checksum(a.crc)
    ready, reads = {}, []

    class PairedWeights(graph.Weights):
        def tensor(self,name):
            if not name.endswith(("mlp.gate_proj","mlp.up_proj")):
                return super().tensor(name)
            role, i = int(name.endswith("up_proj")), int(name.split(".")[2])
            if not ready:
                if i != len(reads):
                    raise ValueError("unexpected projection order")
                if i == 0:
                    self.decoder = torch.jit.load(str(a.fraction))
                values = torch.empty((112,2,128,4096),device="cuda")
                mu = torch.from_numpy(np.tile(means[i],(8,1))).cuda()
                paid, total_parent, total_child = [], 0, 0
                for j in range(0,112,8):
                    parents, children = [], []
                    for k in range(j,j+8):
                        seq = 112*i+k
                        rec = index[seq*RECORD.size:(seq+1)*RECORD.size]
                        b, c = read_pair(bp.fileno(),cp.fileno() if mask[i,k] else None,seq,rec,crc=crc)
                        parents.append(b)
                        total_parent += len(b)
                        if c is not None:
                            paid.append(k)
                            total_child += len(c)
                        children.append(c if c is not None else bytes(262144))
                    def cu(parts):
                        return torch.frombuffer(bytearray(b"".join(parts)),dtype=torch.uint8).cuda()
                    flags = torch.from_numpy(np.repeat(mask[i,j:j+8],2)).cuda()
                    values[j:j+8] = self.decoder(cu(parents),cu(children),mu,flags).reshape(8,2,128,4096)
                reads.append([i,total_parent,paid,total_child])
                for r in (0,1):
                    ready[r] = values[:,r].reshape(14336,4096).contiguous()
            self.audit[name] = ["HQRPAIR1",i,role]
            return ready.pop(role)

    with (a.bank/"base.pack").open("rb") as bp, (a.bank/"res.pack").open("rb") as cp:
        with patch.object(graph,"Weights",PairedWeights), patch.object(graph,"CAL_INPUT",pin):
            with torch.jit.optimized_execution(False):
                graph.run(SimpleNamespace(inputs=a.inputs,gguf=a.gguf,lib=a.ggml,out=a.output))
    from harpq.recoverable_pairs import receipt
    receipt(mask,reads)
    with (a.output/"reads.json").open("x") as f:
        json.dump(reads,f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True,dest="mode")
    pp = sub.add_parser("plans")
    pp.add_argument("out",type=Path)
    pp.add_argument("--shifted",action="store_true")
    s = sub.add_parser("score")
    for k in ("inputs","gguf","ggml","crc","bank","fraction","plan_dir"):
        s.add_argument(k,type=Path)
    s.add_argument("count",type=int,choices=COUNTS)
    s.add_argument("output",type=Path)
    s.add_argument("--holdout-panel",type=Path)
    s.add_argument("--shifted",action="store_true")
    a = p.parse_args()
    if a.mode == "plans":
        plans(a.out, a.shifted)
    else:
        from harpq import mixtral_wsl as wsl
        from audit_ffn_floor import GPU
        with wsl.gpu_lock(GPU):
            score(a)
