"""Archive systemd's independent outcome when its default OOM policy stops the whole scope."""
import argparse,json,re,subprocess
from pathlib import Path
from budget_scope import save
from granite_harp_pressure import digest
from harpq.granite_pressure import unit_oom


def record(d):
    cold=json.loads((d/"cold.json").read_text())
    if not re.fullmatch(r"run-[a-z0-9]+\.scope",cold["group"]):raise ValueError("invalid transient unit name")
    fields="Id,Result,LoadState,ActiveState,MemoryMax,MemoryPeak,MemorySwapMax,OOMPolicy"
    raw=subprocess.check_output(["systemctl","--user","show",cold["group"],"-p",fields],text=True)
    props=dict(line.split("=",1) for line in raw.splitlines())
    if not unit_oom(cold,props) or (d/"child.json").exists():raise ValueError("not a confirmed host OOM")
    markers=[l.split()[1] for l in (d/"child.log").read_text().splitlines() if l.startswith("HARP_STAGE ")]
    if not markers:raise ValueError("no worker execution")
    save(d/"admission.json",dict(outcome="host_oom",unit=props,cold=digest(d/"cold.json"),
                                 log=digest(d/"child.log"),markers=markers))
    print(digest(d/"admission.json"),"host_oom",markers[-1])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("dir",type=Path)
    record(p.parse_args().dir)
