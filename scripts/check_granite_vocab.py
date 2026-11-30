"""Check the actual vocabulary library, not just the GGUF writer's success exit."""
import argparse,subprocess
from pathlib import Path
from transformers import AutoTokenizer
from audit_granite_control import read,require
from audit_granite_dev import DEV,GROUP_DEV
from harpq.integrity import sha256_file
from harpq.marian_assets import verify_asset
from harpq.publication_assets import GRANITE
from prepare_marian_bands import save


def run(a):
    vocab="6c0a4e392c921995daa354f87e9b7f00c858a0a0c5786e2ba124ff3b55be7eed"
    require(sha256_file(a.gguf)==vocab and sha256_file(a.library)=="90f20a9d91046b6a2e8711f06b500c32c4be403c7cb7435c31b12660b728e12c","unsealed inputs")
    for k,spec in GRANITE[2].items():
        if k in ("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json"):verify_asset(a.assets/k,*spec)
    tok=AutoTokenizer.from_pretrained(a.assets,local_files_only=True,trust_remote_code=False)
    seqs=read(a.a,DEV)["rows"]+read(a.b,GROUP_DEV)["rows"]
    require(len(seqs)==128 and all(len(x)==65 for x in seqs),"training panels")
    samples=["The library opens at","Water freezes when","  A\tB\r\nC","1.234,56 €","İstanbul’da – ölçü",
             "GPU→RAM→SSD 🧮","e\u0301 ≠ é","中文  العربية","\n\n---\n","a/b_c42"]
    samples.extend(tok.decode(row,skip_special_tokens=False,clean_up_tokenization_spaces=False) for row in seqs)
    require(all("\0" not in s for s in samples),"probe framing")
    raw=subprocess.run([str(a.exe),str(a.gguf)],input=("\0".join(samples)+"\0").encode(),stdout=subprocess.PIPE,check=True)
    other=[list(map(int,s.split())) for s in raw.stdout.decode("ascii").splitlines()]
    expected=[tok.encode(s,add_special_tokens=False) for s in samples]
    require(len(expected)==len(other),"missing tokenizer output")
    mismatches=[i for i,(x,y) in enumerate(zip(expected,other,strict=True)) if x!=y]
    save(a.out,dict(gguf=vocab,exe=sha256_file(a.exe),library=sha256_file(a.library),panels=[DEV,GROUP_DEV],
          probes=len(samples),ids=sum(map(len,expected)),mismatches=mismatches,
          canonical_windows=sum(x==y for x,y in zip(expected[10:],seqs,strict=True)),pass_all=not mismatches))
    require(not mismatches,"not all native tokenizer IDs matched")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","gguf","exe","library","a","b","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
