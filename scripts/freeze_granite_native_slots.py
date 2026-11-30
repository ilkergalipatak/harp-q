"""Export only a 768-byte placement table, never a prospective route or a weight."""
import argparse
from pathlib import Path
from audit_granite_control import read
from audit_granite_rtn_cache import SLOTS
from harpq.granite_native_cache import slot_map
from harpq.integrity import sha256_file


def freeze(path,out,width=2):
    r=read(path,SLOTS)
    for name in ("zero",f"frequency{width}",f"seeded{width}"):
        f=out/(name+".slots")
        with f.open("xb") as w:w.write(slot_map(r["seeded" if name.startswith("seeded") else "frequency"],name!="zero",width=width))
        print(name,sha256_file(f))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ranks",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--width",type=int,choices=(1,2),default=2)
    a=p.parse_args();freeze(a.ranks,a.out,a.width)
