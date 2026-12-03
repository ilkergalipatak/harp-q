"""Read-only reconstruction of selected import resolutions. No env dump, imports or model loads."""
import argparse
import importlib.metadata as metadata
from importlib.util import find_spec
import json
from pathlib import Path
import sys
try:from harpq.replay_sources import DIRECT,FALLBACK,source_map,gguf_reader_identity
except ModuleNotFoundError as exc:
    if exc.name!="harpq.replay_sources":raise
    from replay_sources import DIRECT,FALLBACK,source_map,gguf_reader_identity


def record(root):
    sources={}
    for name in (*DIRECT,*FALLBACK):
        spec=find_spec("harpq."+name) if name in FALLBACK else None
        spec=spec or find_spec(name)
        if spec is None:raise ValueError("missing registered module: "+name)
        sources[name]=Path(spec.origin)
    out=source_map(root,sources)
    out["versions"]={n:metadata.version(n) for n in ("torch","triton","numpy","transformers","nvidia-cuda-cupti-cu12")}
    out["gguf_reader"]=gguf_reader_identity(root,find_spec("gguf").origin)
    out["python"]=list(sys.version_info[:3])
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("private_root",type=Path)
    p.add_argument("--verify",type=Path);a=p.parse_args();v=record(a.private_root)
    if a.verify and v!=json.loads(a.verify.read_bytes()):p.error("source resolution or version differs")
    print(json.dumps(v,sort_keys=True,indent=2))
