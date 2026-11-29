"""Qualify the pinned WSL trace bridge with actual O_DIRECT extents, no checkpoint needed."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from audit_mixtral_traffic import inventory, verify_trace
from check_native_chunks import fixture
from harpq import mixtral_wsl as wsl
from harpq.chunk_container import ChunkedContainerReader
from harpq.integrity import sha256_file
from harpq.mixtral_phase import read_panel
from harpq.mixtral_plan import FIRST, FIRST_SIZE, FIRST_SHA
from harpq.moe_demand import GROUPS, group_options
from mixtral_panel_inputs import RECEIPT, TABLE


def check_assets(assets):
    shard = assets/FIRST
    if shard.stat().st_size != FIRST_SIZE or sha256_file(shard) != FIRST_SHA:
        raise ValueError("wrong first shard")
    read_panel(assets/"inputs", long_decode=True)
    package = assets/"package"
    from types import SimpleNamespace
    from run_mixtral_block import setup
    receipt, *_ = setup(SimpleNamespace(package=package, kind="pretrained", receipt_sha=RECEIPT))
    options = group_options(package, RECEIPT, "demand-stage", TABLE)
    for group in GROUPS:
        folder = package/group
        if sha256_file(folder/"demand.sha256") != options(folder)["trusted_demand_sha256"]:
            raise ValueError(f"wrong transferred packet sidecar: {group}")
    inventory(package, receipt)


def probe(gpu, library, assets):
    if sha256_file(library) != wsl.TRACE_SHA:
        raise ValueError("unqualified WSL trace library")
    if assets is not None:
        check_assets(assets)
    versions = {n:version(n) for n in ("torch","transformers","safetensors","numpy")}
    if versions != dict(torch="2.7.1+cu126", transformers="4.51.3", safetensors="0.5.3", numpy="2.3.5"):
        raise ValueError(f"wrong pilot runtime: {versions}")
    samples = wsl.check_idle(gpu)
    wsl.verify_cuda_mask(gpu)
    import torch
    import mixtral_vo_worker  # exercise actual worker imports before admitting model work
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise ValueError("single CUDA device with BF16 required")
    name="model.layers.0.self_attn.q_proj"
    with tempfile.TemporaryDirectory() as scratch:
        path=Path(scratch)/"fixture"
        fixture(path, shapes=[(name,(128,128))], group=128)
        with ChunkedContainerReader(path) as src:
            records=sorted(src.records,key=lambda r:(r.stage,r.metadata["chunk_index"]))
            plan=[]
            for prefix in (1,2,3,4):
                for r in records:
                    if r.stage<prefix:
                        st=(path/r.pack_name).stat()
                        plan.append(("harpq_extent",st.st_dev,st.st_ino,r.offset,((r.length+4095)//4096)*4096))
        result=subprocess.run([sys.executable,"scripts/check_torch_projection.py",str(library),str(path)],
                              text=True,stderr=subprocess.PIPE,stdout=subprocess.PIPE)
        if result.returncode:raise RuntimeError(result.stderr[-3000:])
        verify_trace(result.stderr.splitlines(),plan)
    return dict(profile=wsl.PROFILE,gpu=gpu,trace_library=wsl.TRACE_SHA,versions=versions,
                idle_samples=samples,verified_fixture_reads=len(plan),assets_checked=assets is not None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",required=True,type=wsl.full_gpu)
    p.add_argument("--library",required=True,type=Path)
    p.add_argument("--assets",type=Path)
    args=p.parse_args()
    with wsl.gpu_lock(args.gpu):
        print(json.dumps(probe(args.gpu,args.library,args.assets),sort_keys=True))
