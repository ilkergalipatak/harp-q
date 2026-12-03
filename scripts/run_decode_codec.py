"""Run sealed G23 without its profiler; attest which lossless payload decoder was used."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from price_anchor_parent import Rans
from price_online_lease import checked,SPLIT
from replay_online_lookup import LIB,STUDY
import serve_middle_bank as bank


def run(mode, study, pin, worker):
    receipt=checked(study/"builder.json",pin)
    variant="hybrid" if "hybrid" in receipt else "literal"
    expected_size=1894719488 if variant=="hybrid" else 1898389504
    if mode not in ("lut",variant) or receipt["old"]!=SPLIT or receipt["bank_bytes"]!=expected_size:
        raise ValueError("unrecognized bank or arm")
    original=Path.cwd()
    look=original/"online-lease.5elRAF"
    lib=look/"rans-pair.so"
    if sha256(lib.read_bytes()).hexdigest()!=LIB or not checked(look/"rans-report.json",STUDY)["admit"]:
        raise ValueError("unqualified native entropy decoder")
    calls=0
    class Pinned(Rans):
        def __init__(self,_):
            super().__init__(lib)
            lut=self.lib.hq_anchor_dec_lut
            lut.argtypes=self.lib.hq_anchor_dec.argtypes
            lut.restype=self.lib.hq_anchor_dec.restype
            self.lib.hq_anchor_dec=lut
        def decode(self,ctx,body):
            nonlocal calls
            if mode=="literal": raise ValueError("literal pack requested entropy decode")
            calls+=1
            return super().decode(ctx,body)
    out=Path(os.environ["OUT"])
    bankpin=SPLIT if mode=="lut" else receipt[variant]
    if mode!="lut":
        os.chdir(study/"bank"/"variant"/variant)
    try:
        with patch.object(bank,"BANK",bankpin),patch.object(bank,"Rans",Pinned):
            sys.argv=[str(worker),"split"]
            runpy.run_path(str(worker),run_name="__main__")
    finally:
        os.chdir(original)
    if calls!={"lut":90160,"literal":0,"hybrid":7*133*16}[mode]:
        raise ValueError("wrong decoder activity")
    with (out/"codec.json").open("x") as f:
        print(json.dumps(dict(mode=mode,calls=calls,lib=LIB,bank=bankpin,builder=pin,
            result=sha256((out/"split.json").read_bytes()).hexdigest()),sort_keys=True),file=f)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("active checks required")
    run(sys.argv[1],Path(sys.argv[2]).resolve(),sys.argv[3],Path(sys.argv[4]).resolve())
