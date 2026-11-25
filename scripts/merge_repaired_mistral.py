"""Assemble a verified, separately selectable v2 projection family. No shared weights are copied."""
import argparse
from pathlib import Path
from audit_compact_budget import bound,read,require
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_spec import names
from harpq.streamed_assets import merge_containers
from harpq.w4_confirmation import CANDIDATE
from run_mistral_pilot import save


def merge(a):
    before=read(bound(a.pilot/'full/receipt.json',RECEIPT_SHA))
    original=read(bound(a.pilot/'full/weights/manifest.json',before['manifest_sha256']))
    repaired=read(bound(a.parts/'receipt.json',a.parts_sha))
    require((repaired['source'],repaired['prefix'],repaired['rule'])==
            (RECEIPT_SHA,CANDIDATE,'fit-current-residual-2ls-v1') and repaired['parts'].keys()==names(True)[0],
            'incorrect repair family')
    sources={}
    for n,v in repaired['parts'].items():
        folder=a.parts/n;bound(folder/'manifest.json',v['manifest']);sources[n]=folder
    a.out.mkdir(mode=0o700)
    m=merge_containers(sources,a.out/'weights',checksum=native_checksum(a.library))
    sizes=lambda z:[(v['name'],v['size']) for v in z['packs']]
    require(m['matrices']==original['matrices'] and m['packet_count']==original['packet_count']==47104 and
            m['packs'][:2]==original['packs'][:2] and sizes(m)==sizes(original),'different geometry, base or v2 costs')
    save(a.out/'family.json',dict(original=RECEIPT_SHA,frozen_w4=CANDIDATE,repair=a.parts_sha,
         manifest=sha256_file(a.out/'weights/manifest.json'),sizes=sizes(m),packets=m['packet_count']))
    print('merged family',sha256_file(a.out/'family.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parts-sha',required=True)
    for k in ('pilot','library','parts','out'):p.add_argument('--'+k,type=Path,required=True)
    merge(p.parse_args())
