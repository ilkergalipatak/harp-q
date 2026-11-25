"""Reconstruct every GGUF event and compare all five lanes with the sealed HARP timing."""
import argparse
from pathlib import Path
import re
import numpy as np

from audit_compact_budget import bound,read,require
from harpq.cross_engine import cases,name,horizons,control_witness,MEASURED,DRIVER
from harpq.integrity import sha256_file
from harpq.history_lookup import replay_lookup
from harpq.memory_envelope import measured_intervals
from harpq.repaired_envelope import CONTROL,PACKAGE,UPPER_IDS,auth32_name
from run_mistral_pilot import save
from score_llama_control import GGUF,Q6


def audit(a):
    old=read(bound(a.measured,MEASURED));ids=np.load(bound(a.ids,UPPER_IDS),allow_pickle=False)
    bound(a.control,DRIVER);bound(a.root/'prefix-control',CONTROL)
    require(ids.shape==(64,65),'wrong prompt set')
    files={'q4':bound(a.root/'fixtures/q4.gguf',GGUF),'q6':bound(a.root/'mistral-q6_k.gguf',Q6)}
    rows={};seen=set();sequences={};last=0
    for row,arm,rep in cases():
        label=name(row,arm,rep);d=a.root/label;s=read(d/'scope.json')
        expected=dict(arm=arm,auth32_row=row,ids=ids[row,:16].tolist(),host_gib=2,gpu_mib=2560,
                      limit=2<<30,swap=0,cache_mib=None,rc=0,cold_resident_pages=0,sustained=True,
                      file_pages=(files[arm].stat().st_size+4095)//4096,repaired_study=PACKAGE,
                      fixture_control=CONTROL,control_sha256=DRIVER)
        require(all(s[k]==v for k,v in expected.items()) and s['cgroup'] not in seen and
                s['cgroup'].endswith('.service') and 0<s['peak']<=s['limit'] and s['launch']>last and
                s['events']['oom']==s['events']['oom_kill']==0,'wrong process, order or memory envelope')
        seen.add(s['cgroup'])
        log=d/'logs/server.log'
        clients=set(re.findall(r'Client \{PID: (\d+), Context ID: \d+\} connected',log.read_text()))
        require(len(clients)==1,'expected one model process on private MPS')
        err=bound(d/'stderr',s['stderr']).read_text();probe,io=control_witness(arm,err)
        e=[list(map(int,line.split())) for line in bound(d/'stdout',s['stdout']).read_text().splitlines()]
        t=measured_intervals(e,io,probe,s['launch'],sustained=True);last=e[-1][-1]
        require(t['tokens']==sequences.setdefault((row,arm),t['tokens']),'unstable greedy repeat')
        rows[label]=dict(**t,scope=sha256_file(d/'scope.json'),peak=s['peak'],source=sha256_file(log))
    pairs={};lookup={}
    for row in (7,31):
        lookup[row]=replay_lookup(ids[row,:16].tolist(),old['rows'][auth32_name(row,'helper','A')]['tokens'])
        for rep in ('A','B'):
            arms={k:old['rows'][auth32_name(row,k,rep)] for k in ('fast','serial','helper')}
            arms.update({k:rows[name(row,k,rep)] for k in files})
            pairs[f'{row}{rep}']=horizons(arms)
    return dict(harp=MEASURED,driver=DRIVER,gguf=dict(q4=GGUF,q6=Q6),ids=UPPER_IDS,rows=rows,pairs=pairs,
                offline_harp_lookup=lookup)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','control','measured','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();save(a.out,audit(a))
