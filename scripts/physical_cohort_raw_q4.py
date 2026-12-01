"""Export eight authenticated external rows, then compare real shifted target losses offline."""
import argparse,json
from pathlib import Path

import numpy as np

from audit_micro_teacher import QUALITY_PINS,archive,ledger,read,require
from audit_qlayer import check_external
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_quality import token_losses
from harpq.physical_cohort import jobs,panel,token_detail
from harpq.qconfirm import check_placement


def run(root,study,primary,pin=None):
    result=read(study/'result.json',primary);pins=ledger(study/'receipts.sha256',result['ledger'])
    require(all(all(v.values()) for v in result['cross_budget'].values()) and len(result['cross_budget'])==8)
    dest=study/'q4-rows'
    if pin:ref=read(dest/'rows.json',pin)
    else:dest.mkdir(mode=0o700)
    manifests={};detail={}
    for key,d in [('wiki',root),('play',root/'second-source-score-v1')]:
        ids=panel(d/'panels/ids.npy',key)
        q=read(d/'quality.json',QUALITY_PINS['wikitext' if key=='wiki' else 'shakespeare'])
        loss=[];matches=[]
        for g,k,i in jobs():
            if k!=key or g!=4:continue
            batch,j=divmod(i,64);part,off=divmod(j,32);e=d/f'external-{batch}'
            ext=read(e/'result.json',q['pins'][2*batch]);chunk=ids[64*batch:64*batch+64]
            check_external(e,ext,chunk,ext['panel'],False)
            r=read(e/str(part)/'report.json',ext['parts'][part]);tag=f'g4-slice{i:03d}-{key}'
            name=f'{key}-{i}.f32';file=dest/name
            meta=dict(parent=r['logits'],parent_row=off,ids=r['ids'],part=ext['parts'][part])
            if not pin:
                parent=e/str(part)/'logits.f32';stderr=e/str(part)/'stderr'
                require(parent.stat().st_size==32*64*32000*4 and sha256_file(parent)==r['logits']
                        and sha256_file(stderr)==r['stderr'])
                check_placement(r,33,stderr.read_text())
                raw=np.memmap(parent,dtype='<f4',mode='r',shape=(32,64,32000))
                with file.open('xb') as f:raw[off].tofile(f)
            require(file.stat().st_size==64*32000*4);meta['sha']=sha256_file(file);manifests[name]=meta
            if pin:require(meta==ref['rows'][name])
            y=np.memmap(file,dtype='<f4',mode='r',shape=(64,32000))
            w=json.loads(bound_bytes(study/tag/'result.json',pins[tag+'/result.json'],2<<20))
            x,_=archive(study/tag/'teacher.npz',w['panels']['teacher']['archive'],64)
            labels=ids[i,1:][None]
            a,b=[token_losses(z[None],labels)[0] for z in (x,y)]
            cell=result['periods'][tag]
            require(abs(a.mean()-cell['physical_nll'])<=1e-12 and abs(b.mean()-cell['external_nll'])<=1e-12
                    and cell['external_nll']==r['windows'][off])
            loss.extend(a-b);matches.extend(x.argmax(1)==y.argmax(1))
        detail[key]=token_detail(loss,matches)
        require(abs(detail[key]['mean_delta_nll']-result['source_caps']['g4/'+key]['delta_nll'])<=1e-12)
    receipt=dict(primary=primary,rows=manifests)
    if pin:require(receipt==ref)
    else:
        with (dest/'rows.json').open('x') as f:print(json.dumps(receipt,sort_keys=True),file=f)
    return dict(primary=primary,raw_rows=sha256_file(dest/'rows.json'),detail=detail,
                checked_parent_bytes=len({v['parent'] for v in manifests.values()})*32*64*32000*4,
                portable_bytes=len(manifests)*64*32000*4)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('study',type=Path)
    p.add_argument('primary');p.add_argument('--portable-pin');a=p.parse_args()
    print(json.dumps(run(a.root,a.study,a.primary,a.portable_pin),sort_keys=True,allow_nan=False))
