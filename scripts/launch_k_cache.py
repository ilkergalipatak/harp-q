"""Fresh masked processes and counterbalanced paired clocks. Never resumes by overwriting evidence."""
import argparse,subprocess,sys
from pathlib import Path


def launch(a):
    w=a.study;r=a.parent;k=a.packs;py=Path(sys.executable)
    cert=k.parent/'out/certify/result.json'
    for rep in range(2):
        for gib in ((2,4) if rep==0 else (4,2)):
            for row in (0,1):
                for extra in ((0,800) if (row+rep)%2==0 else (800,0)):
                    tag=f'r{rep}-g{gib}-p{row}-x{extra}'
                    out=w/'out'/tag;out.mkdir(mode=0o700)
                    cmd=['systemd-run','--user','--quiet','--scope','-p',f'MemoryMax={gib}G','-p','MemorySwapMax=0','--',
                         'bwrap','--ro-bind','/','/','--dev-bind','/dev','/dev','--proc','/proc','--tmpfs',r]
                    for p in [Path(sys.prefix),r/'lib',a.lib,w/'src',k,cert,a.cal]:cmd+=['--ro-bind',p,p]
                    for p in [w/'tmp',out,Path.home()/'.cache/harpq-gpu-locks']:cmd+=['--bind',p,p]
                    cmd+=['--chdir',w/'src','--',py,'-u','scripts/run_k_cache.py',r,k,cert,a.cal,a.lib,out,*a.hidden,
                          '--gib',str(gib),'--row',str(row),'--extra',str(extra)]
                    print('START',tag,flush=True)
                    with (out/'log').open('x') as log:
                        subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=240)
                    print('DONE',tag,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parent','study','packs','cal','lib'):p.add_argument(k,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);launch(p.parse_args())
