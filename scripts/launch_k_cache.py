"""Fresh masked processes and counterbalanced paired clocks. Never resumes by overwriting evidence."""
import argparse,json,subprocess,sys
from pathlib import Path
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes


def paired_jobs(fused):
    arms = ('dense', 'fused') if fused else (0, 800)
    for rep in range(2):
        for gib in ((2,4) if rep==0 else (4,2)):
            for row in (0,1):
                for extra in (arms if (row+rep)%2==0 else arms[::-1]):
                    tag=f'r{rep}-g{gib}-p{row}-x{extra}'
                    yield tag, gib, row, extra


def long_jobs(gate):
    if not (gate.get('timing_signal') and gate.get('warm_io_exact') and isinstance(gate.get('cases'),dict)
            and len(gate['cases'])==16):
        raise ValueError('long series requires the complete verified primary series')
    return [(4,'dense'),(2,'fused'),(4,'fused')]


def launch(a):
    w=a.study;r=a.parent;k=a.packs;py=Path(sys.executable)
    cert=k.parent/'out/certify/result.json'
    fused = getattr(a, 'kernel', None)
    long = getattr(a,'long_receipt',None)
    src = w/('long-src' if long else 'src')
    if long:
        gate=json.loads(bound_bytes(w/'audit.json',long,1<<20))
        if not fused or sha256_file(fused)!=gate['kernel']:raise ValueError('wrong kernel')
        jobs=[(f'long-g{g}-{arm}',g,0,arm) for g,arm in long_jobs(gate)]
    else:jobs=paired_jobs(fused)
    for tag,gib,row,extra in jobs:
        out=w/'out'/tag;out.mkdir(mode=0o700)
        cmd=['systemd-run','--user','--quiet','--scope','-p',f'MemoryMax={gib}G','-p','MemorySwapMax=0','--',
             'bwrap','--ro-bind','/','/','--dev-bind','/dev','/dev','--proc','/proc','--tmpfs',r]
        for p in [Path(sys.prefix),r/'lib',a.lib,src,k,cert,a.cal]:cmd+=['--ro-bind',p,p]
        if fused:cmd+=['--ro-bind',fused,fused]
        for p in [w/'tmp',out,Path.home()/'.cache/harpq-gpu-locks']:cmd+=['--bind',p,p]
        worker = 'run_k_fused.py' if fused else 'run_k_cache.py'
        cmd+=['--chdir',src,'--',py,'-u','scripts/'+worker,r,k,cert,a.cal,a.lib,out,*a.hidden,
              '--gib',str(gib),'--row',str(row)]
        cmd += ['--path',extra,'--kernel',fused] if fused else ['--extra',str(extra)]
        if long:cmd+=['--long']
        print('START',tag,flush=True)
        with (out/'log').open('x') as log:
            subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=360 if long else 240)
        print('DONE',tag,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parent','study','packs','cal','lib'):p.add_argument(k,type=Path)
    p.add_argument('--kernel',type=Path,help='compare dense expansion with a built single-token K projection')
    p.add_argument('--long-receipt',help='sealed primary audit; enable the separate 32-step tail-RAM check')
    p.add_argument('hidden',nargs=3,type=Path);launch(p.parse_args())
