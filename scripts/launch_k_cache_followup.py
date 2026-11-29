"""Run an independent score oracle, separated diagnostic and/or admitted RAM extension in fresh workers."""
import argparse,json,subprocess,sys
from pathlib import Path
from harpq.lazy_experts import bound_bytes


def launch(a):
    w,r,k=a.study,a.parent,a.packs;src=w/'phase-src';cert=k.parent/'out/certify/result.json'
    if a.mode=='reference':jobs=[('reference',None,'reference_k_cache.py',[])]
    elif a.mode=='profile':jobs=[(f'phase-{g}',g,'profile_k_cache.py',['--gib',str(g)]) for g in (2,4)]
    else:
        gate=json.loads(bound_bytes(w/'audit.json',a.audit_sha,1<<20))
        if not (gate['host_peaks_pass'] and gate['warm_io_exact'] and len(gate['cases'])==16 and
                all(v['peak']+512*2**20<=g*2**30 for g in (2,4) for k1,v in gate['cases'].items()
                    if f'-g{g}-' in k1 and k1.endswith('x800'))):
            raise ValueError('insufficient verified host headroom or primary evidence')
        jobs=[(f'host-{g}-p{row}',g,'run_k_cache.py',['--gib',str(g),'--row',str(row),'--extra','800','--tail-ram','512'])
              for g,row in [(4,0),(2,1),(2,0),(4,1)]]
    for label,gib,script,opts in jobs:
        out=w/label;out.mkdir(mode=0o700)
        cmd=[] if gib is None else ['systemd-run','--user','--quiet','--scope','-p',f'MemoryMax={gib}G','-p','MemorySwapMax=0','--']
        cmd+=['bwrap','--ro-bind','/','/','--dev-bind','/dev','/dev','--proc','/proc','--tmpfs',r]
        for p in [Path(sys.prefix),r/'lib',a.lib,src,k,cert,a.cal]:cmd+=['--ro-bind',p,p]
        for p in [w/'tmp',out,Path.home()/'.cache/harpq-gpu-locks']:cmd+=['--bind',p,p]
        cmd+=['--chdir',src,'--',sys.executable,'-u','scripts/'+script,r,k,cert,a.cal,a.lib,out,*a.hidden,*opts]
        print('START',label,flush=True)
        with (out/'log').open('x') as log:subprocess.run(cmd,check=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=240)
        print('DONE',label,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('reference','profile','host'))
    for n in ('parent','study','packs','cal','lib'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);p.add_argument('--audit-sha');launch(p.parse_args())
