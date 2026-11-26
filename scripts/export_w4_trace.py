"""Resolve a finished Nsight capture without overwriting or repeating a GPU measurement."""
import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from harpq.integrity import sha256_file

IMPORTER='/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter'


def versions():
    return tuple(subprocess.check_output([tool,'--version'],text=True).strip().split()[-1]
                 for tool in ('nsys',IMPORTER))


def convert(raw,out):
    with (out.parent/'import.log').open('x') as log:
        subprocess.run([IMPORTER,'-i',str(raw),'-o',str(out)],stdout=log,stderr=subprocess.STDOUT,check=True)


def report_file(d,read_versions=versions,import_raw=convert):
    report=d/'capture.nsys-rep'
    for f in (report,d/'capture.qdrep'):
        if f.is_file() and f.stat().st_size:return f
    raw=d/'capture.qdstrm'
    if not raw.is_file() or not raw.stat().st_size:raise ValueError('no complete report or retained raw trace')
    if report.exists():raise FileExistsError(report)
    ns,imp=read_versions()
    if not ns or ns!=imp:raise ValueError('nsys/importer build version mismatch')
    pin=sha256_file(raw)
    # This importer can update its input with telemetry metadata after a successful conversion.
    with TemporaryDirectory(dir=d,prefix='.qdstrm-') as work:
        copy=Path(work)/raw.name;shutil.copyfile(raw,copy)
        if sha256_file(copy)!=pin:raise ValueError('raw trace changed during copy')
        import_raw(copy,report)
    if sha256_file(raw)!=pin:raise ValueError('retained raw trace changed')
    if not report.is_file() or not report.stat().st_size:raise ValueError('importer did not produce a report')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args()
    print(report_file(a.directory))
