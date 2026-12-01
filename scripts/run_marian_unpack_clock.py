"""Qualified operator, three physical policies, two tasks; no internal timing probes."""
import argparse
import json
import subprocess
from pathlib import Path

from audit_marian_bands import GPU,read,require
from harpq.integrity import sha256_file
from harpq.marian_unpack import admission,periods
from harpq.mixtral_wsl import check_idle,verify_cuda_mask

FETCH='ede3c8661e4515a4973d329ce0150e92b98283287486648c14046aaa7cf544b5'
STATIC='a40e7d00036ab6bbad2b36449bedd130c376b8bb22355934d590e91610a62d57'


def run(root,src,mar,d,crc,op):
    require(sha256_file(mar/'wmt-study/fetch-split-v1/audited-v2.json')==FETCH,'wrong diagnostic')
    admission_pin=sha256_file(d/'operator.json')
    lib_pin=admission(read(d/'operator.json',admission_pin))
    require(sha256_file(op)==lib_pin,'operator changed after device test')
    pins={'operator.json':admission_pin}
    for arm in ('stream','teacher-stream'):
        for j,(cell,i) in enumerate(periods()):
            idle=f'idle-{arm}-{j}.json'
            with (d/idle).open('x') as f:json.dump(check_idle(GPU),f,sort_keys=True)
            verify_cuda_mask(GPU)
            subprocess.run(['bash',src/'scripts/run_marian_cache.sh',root,src,mar,d/cell,
                            'folded' if cell=='folded' else 'wide',arm,crc,STATIC,f'policy{i}',
                            *([op,lib_pin] if cell=='fused' else [])],check=True)
            name=f'{cell}/{arm}/p{i}/manifest.json'
            for key in (idle,name):pins[key]=sha256_file(d/key)
            # Reject broken scores/ranges immediately, before starting another GPU process.
            from audit_marian_unpack_clock import verified_period
            verified_period(mar/'wmt-study',d,arm,cell,i,pins[name],lib_pin)
    with (d/'receipts.sha256').open('x') as f:
        for name,pin in pins.items():f.write(f'{pin}  {name}\n')
    print('LEDGER',sha256_file(d/'receipts.sha256'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','src','mar','out','crc','op'):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.root,a.src,a.mar,a.out,a.crc,a.op)
