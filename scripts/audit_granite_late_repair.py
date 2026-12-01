"""Audit the three compact BMM panels, never translating a component pass into a decoder pass."""
import argparse
import json
from pathlib import Path

from audit_granite_bmm import GOLD, INPUT
from audit_granite_pair import ledger
from audit_marian_bands import GPU, read, require
from granite_late64 import BUDGETS, audit, exe
from harpq.granite_vendor_witness import cases, compare, repair_gate
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

PREVIOUS = Path(__file__).resolve().parents[1]/"docs/evidence/granite-attention64-screen.sha256"


def original_panel():
    lines = [s.split() for s in PREVIOUS.read_text().splitlines() if s and not s.startswith("#")]
    pins = {path:h for h,path in lines}
    require(len(pins)==len(lines), "duplicate original receipt")
    return pins["golden/operands"], pins["golden/reference"]


def report(d, *, portable=False):
    oracle = sha256_file(Path(__file__).with_name("granite_vendor_oracle.py"))
    panels, workers, units = [], {}, []
    for name in ("fit", "fresh"):
        path = d/name
        result = audit(path, sha256_file(path/"receipts.sha256"), portable=portable)
        seals = ledger(path/"receipts.sha256")
        recipe = read(path/"recipe.json", seals["recipe.json"])
        require(recipe["oracle"] == oracle and result["products_pass"], "oracle or output changed")
        require(result == json.loads((path/"result.json").read_text()), "inconsistent replay")
        panels.append(dict(seed=recipe["seed"], operands=seals["golden/operands"], reference=seals["golden/reference"],
                           outputs=[result["workers"][b]["output"] for b in BUDGETS]))
        workers[name] = result["workers"]
        units.extend((path/b/"compact-late64-1/unit").read_text().strip() for b in BUDGETS)
    repair_gate(original_panel(), panels)
    # Independent regeneration was performed on GPU, not inferred from different hashes.
    replay = ledger(d/"initial.sha256")
    for file in ("reference", "operands"):
        require(replay["confirm-fresh/"+file] == panels[1][file], "independent regeneration differs")
        if not portable:
            require(sha256_file(d/"confirm-fresh"/file) == panels[1][file], "changed regenerated file")
    for name in ("fit","fresh"):
        require(replay[name+"/result.json"] == sha256_file(d/name/"result.json"), "changed panel result")
    path = d/"short"
    require(sha256_file(path/"golden/reference") == GOLD, "changed short reference")
    if not portable:
        require(sha256_file(path/"golden/operands") == INPUT, "changed short operands")
    for b, host, cap, ballast in (("tight",224,288,290611312),("wide",384,320,321282160)):
        require(len({sha256_file(exe(d/n,b)) for n in ("fit","fresh","short")}) == 1, "binary mismatch")
        out = path/b/"compact-1"
        verify_admission(GPU,json.loads((path/(b+"-idle.json")).read_text()))
        scope = (out/"scope").read_text().splitlines()
        events = dict(row.split() for row in scope[4:])
        require(scope[:3] == ["rc 0",str(host<<20),"0"] and 0 < int(scope[3]) <= host<<20
                and events["oom"] == events["oom_kill"] == "0","short worker scope")
        unit = (out/"unit").read_text().strip()
        require(unit.startswith(f"harpq-bmm-{b}-compact-1-") and unit.endswith(".scope"), "bad worker unit")
        units.append(unit)
        lines = (out/"native.log").read_text().splitlines()
        def get(tag):
            (values,) = [list(map(int,row.split()[1:])) for row in lines if row.startswith(tag+" ")]
            return values
        peak = ballast+1118208
        fill,before,after = get("GNBALLAST")
        charge,room,delta,n = get("GNDELTA")
        require(get("GXPROBE")==[cap<<20,(cap*5//8)<<20,2] and get("GXBUDGET")==[cap<<20,peak,peak,0,0,0]
                and fill==charge==ballast and abs(before-after-fill)<(2<<20) and room==(cap<<20)-fill
                and delta>0 and n==280, "short device budget")
        with (out/"output").open("rb") as got, (path/"golden/reference").open("rb") as ref:
            require(not any(r["qk"] or r["av"] for r in compare(ref,got,cases())), "short regression")
        require(replay[f"short/{b}/compact-1/output"] == sha256_file(out/"output") == GOLD, "short output")
    require(len(set(units)) == 6, "reused worker scope")
    return dict(panels=panels, workers=workers, late_words_per_panel=result["outputs"],
                short_words=sum(16*(n+64) for n,_ in cases()),exact=True,full_model=False)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path)
    p.add_argument("--portable",action="store_true");a=p.parse_args()
    print(json.dumps(report(a.study,portable=a.portable),sort_keys=True,allow_nan=False))
