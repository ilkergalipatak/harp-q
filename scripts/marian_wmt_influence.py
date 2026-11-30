"""Weight-free deletion diagnostic for the sealed 256-segment WMT witness."""
import argparse,json
from pathlib import Path
from audit_marian_bands import read,require
from harpq.marian_influence import influence

PIN="79e3bcb1f65c943cb790b9b2e5e87781787edf33bcb8330796a27ef4cfe2e3ae"

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("witness",type=Path)
    w=read(p.parse_args().witness,PIN)
    require(len(w["docs"])==256 and len(set(w["docs"]))==170 and sum(w["target_counts"])==18215,"wrong panel")
    result={}
    for arm in ("static","fp32"):
        r=influence(w["docs"],w["target_counts"],w["loss_sums"]["stream"],w["loss_sums"][arm],
                    w["stats"]["stream"],w["stats"][arm])
        r.pop("fp32_gate" if arm=="static" else "static_gate")
        result[arm]=r
    print(json.dumps(dict(witness=PIN,comparators=result),sort_keys=True,allow_nan=False))
