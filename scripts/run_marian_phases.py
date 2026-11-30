"""Four standalone idle-admitted, swap-free subprocesses; no new weights or data."""
import argparse,json,os,subprocess
from pathlib import Path
from audit_marian_bands import GPU,require
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle,verify_cuda_mask

PRIOR='31308e5b35cc9ee5f3282eb915cbb4a1ced0e8453d7ee6f3593c86e2752a92d5'


def run(root,src,mar,out,lib):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU and
            sha256_file(mar/'wmt-study/policy-clock-v1/result.json')==PRIOR,'wrong GPU or previous study')
    pins=[]
    for i in range(4):
        require(not (out/f'p{i}').exists(),'scope already exists')
        idle=check_idle(GPU);verify_cuda_mask(GPU)
        name=f'idle-{i}.json'
        with (out/name).open('x') as f:json.dump(idle,f,sort_keys=True)
        subprocess.run(['bash',src/'scripts/run_marian_cache.sh',root,src,mar,out,'wide','teacher-stream',
                        lib,PRIOR,f'phase{i}'],check=True)
        pins.extend((s,sha256_file(out/s)) for s in (name,f'p{i}/manifest.json'))
    with (out/'receipts.sha256').open('x') as f:
        for name,pin in pins:f.write(f'{pin}  {name}\n')
    print('LEDGER',sha256_file(out/'receipts.sha256'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','src','mar','out','lib'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.root,a.src,a.mar,a.out,a.lib)
