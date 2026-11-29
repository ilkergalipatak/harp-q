"""Separate fitting and each scoring arm, with minimal read-only views."""
import argparse,json,sys,subprocess
from pathlib import Path
from harpq.k_tail import visible_files
from harpq.lazy_experts import bound_bytes
from harpq.integrity import sha256_file
from run_k_fill import MANIFEST,POLICY


def launch(a,arms=None,worker='scripts/run_k_fill.py',suffix='.kfill'):
    r,h=a.parent,a.study;k=a.pack_study;packs=k/'packs';cert=k/'out/certify/result.json'
    policy=a.selection/'out/fit/policy.json';drop=json.loads(bound_bytes(policy,POLICY,65536))['omit']
    m=json.loads(bound_bytes(packs/'manifest.json',MANIFEST,1<<20))
    if arms is None:arms=('probe',) if a.probe_only else ('fit','full','base','half','learned')
    for arm in arms:
        fit=h/'out/fit/run';coeff=h/'coeff';dest=h/'out'/arm;dest.mkdir(mode=0o700)
        split='fit' if arm=='fit' else 'screen'
        cmd=['bwrap','--ro-bind','/','/','--dev-bind','/dev','/dev','--proc','/proc','--tmpfs',r,'--dir',packs]
        for path in [Path(sys.prefix),r/'lib',a.lib,h/'src',cert,policy,h/'panels/seal.json',
                     h/'panels'/(split+'.npy'),*(packs/n for n in visible_files(m,[] if arm in ('fit','full','probe') else drop))]:
            if not path.exists() or not path.is_absolute():raise ValueError('missing source')
            cmd+=['--ro-bind',path,path]
        extra=[]
        if arm in ('learned','probe'):
            cmd+=['--dir',coeff]
            for n in ['fit.json',*(q+suffix for q in drop)]:cmd+=['--ro-bind',fit/n,coeff/n]
            extra=['--fit-sha',sha256_file(fit/'fit.json')]
        for path in [h/'tmp',dest,Path.home()/'.cache/harpq-gpu-locks']:cmd+=['--bind',path,path]
        cmd+=['--chdir',h/'src','--',sys.executable,'-u',worker,arm,r,packs,h/'panels',
              cert,policy,a.lib,coeff,dest/'run',*a.hidden,*extra]
        subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL,timeout=300)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('parent','study','pack_study','selection','lib'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);p.add_argument('--probe-only',action='store_true');launch(p.parse_args())
