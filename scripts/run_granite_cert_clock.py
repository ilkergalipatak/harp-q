"""Run either the eight calibration-free admissions or sixteen separate measured periods."""
from argparse import ArgumentParser
from hashlib import sha256
import json,os,subprocess
from pathlib import Path
from audit_granite_cert import CERT
from audit_granite_pair import ledger,read,require
from harpq.granite_cert_clock import PANEL,PREVIOUS,clock_jobs,panel_view
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle,verify_cuda_mask


def request(panel,k,i):
    return ''.join(' '.join(map(str,row))+'\n' for row in panel_view(panel,k,i)).encode('ascii')


def run(r,src,ctx,measure,qual_pin):
    old=ctx/'frame-cert-v1';d=ctx/'cert-clock-v1';panel=read(d/'panel.json',PANEL)
    require(sha256_file(old/'receipts.sha256')==PREVIOUS and sha256_file(old/'frames.hqgf1')==CERT and
            sha256_file(old/'verified.json')=='c52befb6f6ee1f03a311445d509abbf2d09707c3ecfef761a0bbb2dfb3c562e4','prior qualification')
    seals=ledger(old/'receipts.sha256')
    if measure:
        from audit_granite_cert_clock import qualify
        q=qualify(ctx,qual_pin)
        require(q==json.loads((d/'qualification.json').read_bytes()),'fresh-panel qualification required')
    else:
        for name in ('views','tight','wide'):(d/name).mkdir()
        for k in (0,1):
            for i in (0,1):
                with (d/'views'/f'{k}-{i}.txt').open('xb') as f:f.write(request(panel,k,i))
    records=[]
    for b,tag,arm,k,i in clock_jobs(measure):
        exe=b+'/build/native/cuda/harpq_granite_full';pin=seals[exe];base=d/b
        require(not (base/tag).exists() and sha256_file(old/exe)==pin and
                (d/'views'/f'{k}-{i%2}.txt').read_bytes()==request(panel,k,i),'changed file or reused period')
        gpu=os.environ['CUDA_VISIBLE_DEVICES'];idle=check_idle(gpu);verify_cuda_mask(gpu)
        ap=f'{b}/idle-{tag}.json'
        with (d/ap).open('x') as f:json.dump(idle,f,sort_keys=True)
        subprocess.run(['bash',src/'scripts/run_granite_layout.sh',r,src,ctx.parent,b,'fresh-clock32',pin,
                        arm,str(k),'p'+str(i) if measure else 'q'],check=True)
        pp=f'{b}/{tag}/period.json'
        records.extend((key,sha256_file(d/key)) for key in (ap,pp))
        print(b,tag,records[-1][1],flush=True)
    out=d/('clock.sha256' if measure else 'qualification.sha256')
    with out.open('x') as f:
        for key,pin in records:f.write(f'{pin}  {key}\n')
    print('LEDGER',sha256_file(out),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','src','context'):p.add_argument(k,type=Path)
    p.add_argument('--measure-qualified',metavar='QUAL_LEDGER_SHA')
    a=p.parse_args();run(a.root,a.src,a.context,a.measure_qualified is not None,a.measure_qualified)
