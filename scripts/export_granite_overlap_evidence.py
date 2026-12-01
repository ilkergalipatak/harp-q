"""Export a weight-free replay from closed compact-ahead phases, never from a model directory."""
import argparse
from pathlib import Path
import tarfile
from audit_marian_bands import read,require
from granite_compact_overlap import EXE,roster
from harpq.integrity import sha256_file


def members(clock):
    names=['compact.idx','control.log','red.log','build.log','linux.log','qual.sha256','qual-result.json',
           'regression/input/prompts.txt','confirmation/input/prompts.txt',
           'tight/'+EXE,'wide/'+EXE]
    if clock:names+=['clock.sha256','clock-result.json']
    for p,b,t in roster(False)+(roster(True) if clock else []):
        names.extend(f'{p}/{b}/{t}'+k for k in ('-idle.json','/period.json','/scope.json','/native.log'))
    return names


def export(d,out,qualification,clock):
    for phase,pin in [('qual',qualification)]+([('clock',clock)] if clock else []):
        result=read(d/(phase+'-result.json'),pin)
        require(result['exact'] and result['latency']==(phase=='clock') and
                result['ledger']==sha256_file(d/(phase+'.sha256')),'phase not sealed')
    names=members(bool(clock))
    for name in names:
        path=d/name
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(d.resolve())
                and 0<path.stat().st_size<16<<20,'invalid evidence member '+name)
    with tarfile.open(out,'x:gz',dereference=True) as tar:
        for name in names:tar.add(d/name,arcname=name,recursive=False)
    with tarfile.open(out,'r:gz') as tar:require(tar.getnames()==names,'bad archive inventory')
    return sha256_file(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('archive',type=Path)
    p.add_argument('qual_result_sha');p.add_argument('--clock-result-sha')
    a=p.parse_args();print(export(a.study,a.archive,a.qual_result_sha,a.clock_result_sha))
