"""Mount per-file read-only packet views: omitted planes do not exist in the worker."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from harpq.k_tail import visible_files
from harpq.lazy_experts import bound_bytes
from audit_k_anchor import MANIFEST


def launch(a):
    r,t=a.parent,a.study;k=a.pack_study
    packs=k/'packs';cert=k/'out/certify/result.json';policy=t/'out/fit/policy.json'
    m=json.loads(bound_bytes(packs/'manifest.json',MANIFEST,1<<20))
    p=json.loads(bound_bytes(policy,a.sha,65536))
    host_out=t/'out/holdout';host_out.mkdir(mode=0o700)
    for arm,omit in [('full',[]),('chosen',p['omit']),('control',p['control'])]:
        cmd=['bwrap','--ro-bind','/','/','--dev-bind','/dev','/dev','--proc','/proc','--tmpfs',r,'--dir',packs]
        for path in [Path(sys.prefix),r/'lib',a.lib,t/'src',cert,policy,
                     *(t/'panels'/n for n in ('seal.json','wiki.npy','play.npy')),
                     *(packs/n for n in visible_files(m,omit))]:
            if not path.exists() or not path.is_absolute():raise ValueError('missing required mount')
            cmd+=['--ro-bind',path,path]
        for path in [t/'tmp',host_out,Path.home()/'.cache/harpq-gpu-locks']:
            cmd+=['--bind',path,path]
        cmd+=['--chdir',t/'src','--',sys.executable,'-u','scripts/run_k_tail.py','holdout',
              r,packs,cert,a.lib,t/'panels',host_out/arm,p['seal'],*a.hidden,
              '--choice',policy,'--choice-sha',a.sha,'--arm',arm]
        subprocess.run(cmd,stdin=subprocess.DEVNULL,check=True,timeout=240)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('parent','study','pack_study','lib'):p.add_argument(n,type=Path)
    p.add_argument('sha');p.add_argument('hidden',nargs=3,type=Path);launch(p.parse_args())
