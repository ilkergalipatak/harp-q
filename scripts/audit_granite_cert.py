"""Qualify the frame-certified native decoder without promoting admission timings to speed results."""
from argparse import ArgumentParser
import json
from pathlib import Path
from audit_granite_pair import ledger,read,require,worker
from audit_marian_bands import GPU
from harpq.granite_frame_seal import check_active
from harpq.granite_phases import rows
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

CERT='c9ca197ff0466c68a4aaf4d40142b8867a1418017041a9e3b2b89700c9fc76d3'
PASS='PASS trained W2/W4/W6/W8, suffix, missing, corrupt-parent/data, identity and direct call counts\n'


def audit(ctx,d,pin):
    require(sha256_file(d/'receipts.sha256')==pin,'unsealed candidate')
    pins=ledger(d/'receipts.sha256');old=ctx/'paired-native-v1'
    seal=ledger(Path(__file__).resolve().parents[1]/'docs/evidence/granite-paired-native.sha256')
    require(sha256_file(old/'receipts.sha256')==seal['receipts.sha256'],'baseline ledger')
    extra={'frames.hqgf1','plain-control.log','cert-control.log','tight/build/pair-control'}
    required={f'{b}/{name}' for b in ('tight','wide') for name in
              ('build/native/cuda/harpq_granite_full','admission-0.json','admission-1.json',
               'w0/period.json','w1/period.json')}
    require(set(pins)==required|extra and all(sha256_file(d/k)==v for k,v in pins.items()),'artifact set')
    require(pins['frames.hqgf1']==CERT and (d/'frames.hqgf1').stat().st_size==1572904 and
            all((d/n).read_text()==PASS for n in ('plain-control.log','cert-control.log')),'invalid controls')
    end=0;groups=set();out={}
    for b in ('tight','wide'):
        exe=b+'/build/native/cuda/harpq_granite_full'
        require(pins[exe]!=seal[exe],'not the new deployment')
        for k in (0,1):
            verify_admission(GPU,read(d/b/f'admission-{k}.json',pins[f'{b}/admission-{k}.json']))
            tag=f'{b}/w{k}';key=tag+'/period.json'
            r=read(d/key,pins[key]);prior=read(old/key,seal[key])
            require(r['frame_certificate_sha256']==CERT and all(r[n]==prior[n] for n in
                    ('scores','routes','io','layout','input_mode','inputs','history_sha','map_sha','positions','prompt_sha')),
                    'changed physical payload, route, output or history')
            (g,start,stop),v=worker(ctx,d/tag,b,k,pins[key],pins[exe])
            require(g.startswith('run-') and g not in groups and end<=start<stop and
                    json.loads((d/tag/'scope.json').read_text())=={n:r[n] for n in ('group','host_cap','swap','exe')},
                    'reused scope or wrong admission')
            groups.add(g);end=stop
            log=(d/tag/'native.log').read_text().splitlines()
            require(sha256_file(old/tag/'native.log')==prior['log'],'baseline log')
            before=(old/tag/'native.log').read_text().splitlines()
            check_active(log)
            require(rows(log,'GNRANGE',5)==rows(before,'GNRANGE',5),'changed physical ranges')
            out[tag]=dict(v,scope=g,period=pins[key])
    return dict(ledger=pin,certificate=CERT,certificate_bytes=1572904,workers=out,speed_claim=False)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('context',type=Path);p.add_argument('study',type=Path)
    p.add_argument('pin');a=p.parse_args();print(json.dumps(audit(a.context,a.study,a.pin),sort_keys=True))
