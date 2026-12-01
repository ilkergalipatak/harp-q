"""Reconcile all 1,024 windows, the raw Q4 witness and each new down-only worker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_micro_teacher import ledger,read,require
from audit_micro_wire import MAP,MANIFEST,GPU,verify_admission
from audit_mistral_window_risk import QUALITY_PINS
from audit_qconfirm import audited_windows
from harpq.anchor_confirmation import EXECUTABLE
from harpq.integrity import sha256_file
from harpq.mistral_cell_pack import down_levels
from harpq.mistral_cell_receipts import down_external
from score_llama_control import GGUF

PACK='3a5d5ba9f8701b33a0b59f5533edcf98b478d33354818a5581914e34371f7143'
DEV='ea40796c07756509ad7050829a7edba84661cd1a8668af14fc0ab66efcfd2d06'
WORKER='22b587ca520bca8677440c086a1ab92549ecb45ff209ef9d5850507465f10cf2'


def references(confirm,lang,anchor,raw):
    rows={};refs={}
    for key,name,root in [('wiki','wikitext',confirm),('play','shakespeare',confirm/'second-source-score-v1')]:
        prior=read(root/'quality.json',QUALITY_PINS[name]);seal=prior['seal'] if key=='play' else None
        f,w,_=audited_windows(root,lang,anchor,prior['pins'],raw,seal)
        require(prior['windows']==512 and prior['targets']==32768 and f['panel']==prior['panel'])
        refs[key]=dict(quality=QUALITY_PINS[name],panel=f['panel'],seal=prior['seal'],chunks=f['chunks'],
                       window_hashes={k:sha256(np.asarray(w[k],dtype='<f8').tobytes()).hexdigest() for k in ('micro','external')})
        rows[key]=(w,read(root/'micro-0/result.json',prior['pins'][1]))
    return dict(exe=EXECUTABLE,gguf=GGUF,raw_logit_bytes=2*512*64*32000*4,sources=refs),rows


def report(d,confirm,lang,anchor,pin,raw_pin):
    dev=read(d/'verified.json',DEV);require(dev['advance'] is True and dev['pack']==PACK)
    sub=d/'external-v1';files=ledger(sub/'scores.sha256',pin)
    tags=[f'{k}-{i}-cells' for k in ('wiki','play') for i in range(8)]+['wiki-0-control','play-0-control']
    require(set(files)=={'source.tgz'}|{t+'/result.json' for t in tags} and files['source.tgz']==WORKER)
    checked,rows=references(confirm,lang,anchor,False)
    require(read(sub/'raw-reference.json',raw_pin)==checked)
    scopes=set();reports={}
    for key,(w,old0) in rows.items():
        scores=[];peaks=[]
        for i,mode in [(0,'control')]+[(n,'cells') for n in range(8)]:
            tag=f'{key}-{i}-{mode}/result.json';v=read(sub/tag,files[tag]);verify_admission(GPU,v['idle'])
            require((v['mode'],v['role'],v['external'],v['chunk'],v['panel'],v['pack'],v['gpu'],v['original'],v['map'])==
                (mode,'down',key,i,checked['sources'][key]['chunks'][i],PACK,GPU,MANIFEST,MAP)
                and v['boot']==dev['boot'] and v['scope'].startswith('run-') and 0<v['peak']<=4<<30
                and set(v['windows'])==set(v['down_depths'])=={'micro'} and len(v['batches'])==1)
            scopes.add(v['scope']);ev=dict(x.split() for x in v['events'].splitlines());require(ev['oom']==ev['oom_kill']=='0')
            b=v['batches'][0];levels=v['down_depths']['micro']
            require(levels==dev['down_depths'] and levels==down_levels({f'model.layers.{j}.mlp.down_proj':s for j,s in enumerate(levels)}))
            require(b['arm']=='micro' and b['calls']==224 and b['dense_file_bytes']==dev['aligned_bytes_per_forward']
                    and set(b['selections'])==set(map(str,range(32))) and all(
                        r['pages']==472*4096 and len(bytes.fromhex(r['hash']))==32 and 4096<=r['ranges']<=59*4096
                        for r in b['selections'].values()) and len(v['windows']['micro'])==64)
            if mode=='control':
                require(b==next(x for x in old0['batches'] if x['arm']=='micro') and v['windows']['micro']==w['micro'][:64])
            else:scores.extend(v['windows']['micro']);peaks.append(v['peak'])
        reports[key]=dict(windows=512,targets=32768,host_peak_max=max(peaks),ppl={k:float(np.exp(np.mean(y)))
            for k,y in [('new',scores),('original',w['micro']),('q4',w['external'])]},
            **down_external(scores,w['micro'],w['external']))
    require(len(scopes)==18)
    return dict(development=DEV,pack=PACK,receipts=pin,raw_reference=raw_pin,
                sources=reports,advance=all(r['advance'] for r in reports.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    raw=sub.add_parser('raw');re=sub.add_parser('report')
    for cmd in (raw,re):
        for name in ('confirm','lang','anchor'):cmd.add_argument(name,type=Path)
    raw.add_argument('external',type=Path);re.add_argument('study',type=Path);re.add_argument('pin');re.add_argument('raw_pin')
    a=p.parse_args()
    if a.cmd=='raw':
        require(sha256_file(a.external/'score-control')==EXECUTABLE and sha256_file(a.external/'gguf-exact/mistral-q4_k_m.gguf')==GGUF)
        out,_=references(a.confirm,a.lang,a.anchor,True)
    else:out=report(a.study,a.confirm,a.lang,a.anchor,a.pin,a.raw_pin)
    print(json.dumps(out,sort_keys=True,allow_nan=False))
