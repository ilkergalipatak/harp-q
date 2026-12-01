"""One prespecified technical recovery. Never modify the interrupted study."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from audit_granite_seven import names,paths
from harpq.granite_seven import EXE,jobs
from run_granite_live_ready import digest

LOG="cadc99ab57f543650d1f6bd1ba4648d52b1c2c91855c2c38e213571234ce7cbd"
QUAL="e610fc7f6b6bdd516cf28ccb4131b382609cd2c3d0f11e0b0302f1123b471e02"
BOOT="dedb7dbf-830e-4de3-a6dc-bb528654ce78"
PARTIAL="wide/h5-p3-paired"
def must(ok):
    if not ok:raise ValueError("interrupted study does not match the frozen boundary")

def witnesses(log):
    must(digest(log)==LOG)
    rows=[line.split() for line in log.read_text().splitlines() if not line.startswith("QUALIFIED ")]
    must([k for k,_ in rows]==names(False)+names(True)[:47])
    return rows

def verify_recovery(study):
    archive=study/"interruption"
    rows=witnesses(archive/"run.log")
    must(digest(study/"qualification.json")==QUAL)
    for key,h in rows[:-2]:must(digest(study/key/"scope.json")==h)
    for key,_ in rows[-2:]:must((archive/key/"scope.json").stat().st_size==0)
    must(not (archive/PARTIAL/"scope.json").exists() and
         digest(archive/PARTIAL/"scores.bin")=="f1ad30a804b98c071b9e90380235cadc7a85a7e36daa7c8de6f41f6f74beaee8")
    must((archive/"boot-epochs.txt").read_text().splitlines()==[BOOT]*11)

def run(root,old,study):
    boot=Path("/proc/sys/kernel/random/boot_id")
    must(digest(old/"qualification.json")==QUAL and old.parent==study.parent and old!=study)
    rows=witnesses(old/"run.log"); keys=names(True)
    must(all(not (old/k).exists() and not (old/(k+"-admission.json")).exists() for k in keys[48:]))
    for k,h in rows[:-2]:must(digest(old/k/"scope.json")==h)
    must(all((old/k/"scope.json").stat().st_size==0 for k in keys[45:47]) and keys[47]==PARTIAL
         and not (old/PARTIAL/"scope.json").exists())
    archive=study/"interruption";archive.mkdir()
    shutil.copy2(old/"run.log",archive/"run.log")
    for name in ("qualification.json","receipts.sha256"):shutil.copy2(old/name,study/name)
    for b in EXE:
        (study/b).mkdir()
        (study/b/"build").symlink_to(old/b/"build",target_is_directory=True)
    # Copy evidence, not binaries/model weights; keep all original files untouched.
    for k in names(False)+keys[:48]:
        dest=study if k not in keys[45:48] else archive
        (dest/k).parent.mkdir(exist_ok=True)
        shutil.copytree(old/k,dest/k)
        shutil.copy2(old/(k+"-admission.json"),dest/(k+"-admission.json"))
    with (archive/"boot-epochs.txt").open("x") as epoch:
        for key,(h,b,i,a,_) in zip(keys[45:],list(jobs(True))[45:],strict=True):
            must(boot.read_text().strip()==BOOT)
            subprocess.run([sys.executable,Path(__file__).with_name("run_granite_live_ready.py"),
                            root,study,b,a,EXE[b],"--pair-index",str(h),"--period",str(i),"--qual",QUAL],check=True)
            must(boot.read_text().strip()==BOOT);print(BOOT,file=epoch,flush=True)
            print(key,digest(study/key/"scope.json"),flush=True)
    verify_recovery(study)
    with (study/"clock.sha256").open("x") as f:
        for key in paths(True):print(digest(study/key),key,sep="  ",file=f)
    print("CLOCK",digest(study/"clock.sha256"),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","old","study"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.root,a.old,a.study)
