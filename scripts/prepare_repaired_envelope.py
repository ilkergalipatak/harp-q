"""Create private, independently coldable copies; never link or alter existing model files."""
import argparse
from pathlib import Path
import shutil
from audit_compact_budget import bound,read,require
from harpq.mistral_quality import RECEIPT_SHA
from harpq.repaired_envelope import FAMILY,PACKAGE,CONTROL,receipt
from score_llama_control import GGUF,Q6
from run_mistral_pilot import save


def prepare(a):
    root=a.root.resolve();require(root.name.startswith('harpq-budget.') and not root.stat().st_mode&0o077
        and not any(root.iterdir()),'expected empty private experiment root')
    old=a.pilot/'full';fam=a.prior/'family';r=read(bound(old/'receipt.json',RECEIPT_SHA))
    f=read(bound(fam/'family.json',FAMILY));parts=read(bound(a.prior/'repaired/receipt.json',f['repair']))['parts']
    m=read(bound(fam/'weights/manifest.json',f['manifest']))
    require(f['original']==RECEIPT_SHA and len(parts)==224 and m['packet_count']==47104,'wrong family')
    out=root/'fixtures/full';out.mkdir(parents=True)
    def copy(src,dest,digest):
        require(not dest.exists() and not src.is_symlink(),'expected new regular private copy')
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dest);bound(dest,digest)
    for n,h in dict(r['tokenizer_sha256'],**{'config.json':r['config_sha256']}).items():copy(old/n,out/n,h)
    for n,h in {v['file']:v['sha256'] for v in r['shared'].values()}.items():copy(old/n,out/n,h)
    for b in m['packs']+[m['index']]:copy(fam/'weights'/b['name'],out/'weights'/b['name'],b['sha256'])
    copy(fam/'weights/manifest.json',out/'weights/manifest.json',f['manifest'])
    save(out/'receipt.json',receipt(r,f,parts));bound(out/'receipt.json',PACKAGE)
    for n,h in [('fixtures/q4.gguf',GGUF),('mistral-q6_k.gguf',Q6),('prefix-control',CONTROL)]:
        copy(a.baseline/n,root/n,h)
    (root/'prefix-control').chmod(0o700)
    print('verified',PACKAGE,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pilot','prior','baseline','root'):p.add_argument('--'+k,type=Path,required=True)
    prepare(p.parse_args())
