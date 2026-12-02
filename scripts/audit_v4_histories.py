"""Audit 64-position serial clocks, sealed labels, board traces and actual DMA receipts."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
from audit_live_funded import check
from audit_v4_hot_path import expected
from audit_v4_reuse import ARM,RECEIPTS
from audit_v4_reuse_physical import HOT,KERNEL,stats
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from harpq.split_purchase import INPUT_C,SEAL_C
from harpq.v4_board import board_peak
from harpq.v4_history import HISTORIES
from harpq.v4_serial_control import reduce_steps
from measure_reuse_q4 import GPU

ORDER='16-a-C 16-a-H 16-a-Q 48-a-Q 48-a-H 48-a-C 48-b-C 48-b-H 48-b-Q 16-b-Q 16-b-H 16-b-C'.split()


def audit(d,panel,prior):
    seal=json.loads((panel/'seal.json').read_text());check(sha256_file(panel/'seal.json')==SEAL_C and
        sha256_file(panel/'inputs.i64')==seal['inputs']==INPUT_C and
        sha256_file(panel/'targets.npy')==seal['targets'],'wrong labels')
    labels=np.load(panel/'targets.npy',allow_pickle=False)
    check(labels.shape==(64,65) and labels[:,:64].astype('<i8').tobytes()==(panel/'inputs.i64').read_bytes(),'shifted labels')
    oracle=prior/'reuse-confirm';meta=json.loads((oracle/'result.json').read_text())
    check(sha256_file(oracle/'result.json')==RECEIPTS['confirm'][1] and sha256_file(oracle/'witness.npz')==meta['witness'] and
          sha256_file(oracle/(ARM+'.npz'))==meta['pins'][ARM] and meta['inputs']==INPUT_C,'wrong dense oracle')
    with np.load(oracle/'witness.npz',allow_pickle=False) as a:
        dense=np.stack([a[f'L{i:02d}_paid'][[16,48]] for i in range(32)],axis=2)
    with np.load(oracle/(ARM+'.npz'),allow_pickle=False) as a:
        ref_top=a['top'];ref_nll=np.c_[a['lz'][:,:63]-a['known'],a['lz'][:,-1]-a['last'][np.arange(64),labels[:,-1]]]
    check(sha256_file(prior/'reuse-hot.bool')==HOT,'wrong resident map')
    hot=np.fromfile(prior/'reuse-hot.bool','?');clocks=json.loads((d/'dma-final.json').read_text())['gates']
    check(clocks['4-dma'],'DMA not qualified');candidate='auth-4' if clocks['4-auth'] else 'dma-overlap'
    toolchain=(d/'history-board/toolchain.log').read_text();exe=sha256_file(d/'history-control10')
    check('/private/q4.gguf: OK' in toolchain and re.findall(r'^([0-9a-f]{64})  /[^\n]+/history-control10$',toolchain,re.M)==[exe],'toolchain')
    scopes=set();identity={};quality={};cells={};end=''
    for key in ORDER:
        row,wave,who=key.split('-');row=int(row);q=who=='Q';family='Q' if q else 'H'
        _,pin=HISTORIES[row];check(sha256(labels[row,:64].astype('<i8').tobytes()).hexdigest()==pin,'row pin')
        with (d/f'history-board/{key}.csv').open() as f:board=board_peak(list(csv.reader(f,skipinitialspace=True)),GPU)
        check(end<board['first'],'overlapping runs');end=board['last']
        tag='ring' if who=='H' else candidate
        p=d/f'history-r{row}-q10-{wave}-4' if q else d/f'history-r{row}-{tag}-{wave}-4-1/data'
        o=json.loads((p/'result.json').read_text());verify_admission(GPU,o['idle']);ev=dict(x.split() for x in o['events'].splitlines())
        check(o['scope'].startswith('run-') and o['scope'] not in scopes and o['gpu']==GPU and
              o['gib']==4 and 0<o['host_peak']<=4<<30 and ev['oom']==ev['oom_kill']=='0' and o['ids']==pin,'wrong execution scope')
        scopes.add(o['scope']);sp=p/('scores.f32' if q else 'scores.npy')
        check(sha256_file(sp)==o['scores']==identity.setdefault((row,family),o['scores']),'changed scores')
        z=np.fromfile(sp,'<f4').reshape(64,32000) if q else np.load(sp,allow_pickle=False)
        check(z.shape==(64,32000) and z.dtype==np.float32 and np.isfinite(z).all(),'bad logits')
        v=z.astype('f8');mx=v.max(1);nll=mx+np.log(np.exp(v-mx[:,None]).sum(1))-v[np.arange(64),labels[row,1:]]
        k=f'{row}-{family}';metrics=dict(warm_nll=float(nll[16:].mean()),ppl_48=float(np.exp(nll[16:].mean())))
        cell=dict(host_peak=o['host_peak'],board=board,scores=o['scores'])
        if q:
            log=(p/'control.log').read_text()
            check(sha256_file(p/'control.log')==o['log'] and o['exe']==exe and o['pages']==1066514 and
                  'found 1 CUDA devices:' in log and 'NVIDIA GeForce RTX 4090' in log and
                  re.findall(r'offloaded (\d+)/33 layers to GPU',log)==['10'],'wrong Q4 executable or placement')
            cell['ms']=reduce_steps([tuple(map(int,s.split()[1:])) for s in log.splitlines() if s.startswith('reuse_step ')],z,positions=64)
        else:
            check(o['hot']==HOT and o['bank']==VBANK and o['kernel']==KERNEL and o['pool']==dict(gpu=1027604480,ram=2084683776)
                  and o['cache']==1 and o['frame_bytes']==1791*LEAF and o['index_bytes']<=65536 and
                  0<o['reserved']<=o['cap']==1728<<20 and len(o['traces'])==len(o['steps'])==64,'wrong budget or graph')
            trace=sha256(json.dumps(o['traces'],separators=(',',':')).encode()).hexdigest()
            check(identity.setdefault((row,'trace'),trace)==trace,'changed traces')
            requests=expected(o['traces'],hot);different=0;ordered=0;traffic=[];account=[]
            for pos,(s,groups,req) in enumerate(zip(o['steps'],o['traces'],requests,strict=True)):
                check(len(groups)==len(req)==len(s['ring'])==64 and s['ns']>0 and s['gate_calls']==(32 if pos else 0),'bad step')
                dma=s.get('parent_dma');native=s.get('frame_auth')
                check((dma==['overlap',[None]*64] if who=='C' else dma is None) and
                      (native==[4,[r[4]//LEAF for r in groups]] if who=='C' and tag=='auth-4' else native is None),'wrong treatment')
                for idx,(group,(bill,h,bad),reads) in enumerate(zip(groups,s['ring'],req,strict=True)):
                    i,role,rank,hits,rd,payload,tags,fault=group;up=role=='up';allrank=dense[int(row==48),pos,i]
                    want=allrank[:20] if up else allrank[20:];ordered+=int(list(rank)!=want.tolist())
                    different+=int(set(rank)!=set(want) or (not up and set(rank[:12])!=set(want[:12])))
                    check(i==idx//2 and up==(idx%2==0) and len(rank)==(20 if up else 60) and len(set(rank))==len(rank)
                          and not fault and (payload,tags)==((20 if up else 72)*34*4096,448)
                          and not bad and bill[2]==bill[4]==len(reads) and rd==bill[5]==sum(r[1] for r in reads)
                          and sha256(np.array(reads,'<u8').tobytes()).hexdigest()==h,'incorrect request or device charge')
                if pos>=16:
                    charge=8192+sum(r[4] for r in groups)
                    check(s['parents'][0]==0 and s['proc']==charge,'unexplained guest reads');traffic.append(charge)
                account.append([s['parents'],s['valid'],s['gate_calls']])
            check(identity.setdefault((row,'traffic'),account)==account,'different paid transfers')
            metrics.update(top_mismatch=int(np.count_nonzero(z.argmax(1)!=ref_top[row])),changed_paid_groups=different,
                           changed_order=ordered,max_abs_dense_nll=float(np.max(np.abs(nll-ref_nll[row]))))
            cell.update(ms=stats([s['ns'] for s in o['steps'][16:]]),reserved=o['reserved'],mean_guest=float(np.mean(traffic)),trace=trace)
        quality[k]=metrics;cells[key]=cell
    pairs={}
    for row in (16,48):
        for w in 'ab':
            c,h,q=(cells[f'{row}-{w}-{a}'] for a in 'CHQ')
            pairs[f'{row}-{w}']=dict(reduction=(1-np.array(c['ms'])/h['ms']).tolist(),h_over_q=(np.array(c['ms'])/q['ms']).tolist(),
                                q_no_larger=q['board']['peak_mib']<=c['board']['peak_mib'])
    ppl={k:float(np.exp(np.mean([quality[f'{r}-{k}']['warm_nll'] for r in (16,48)]))) for k in 'HQ'}
    return dict(candidate=candidate,quality=quality,ppl_unique_96=ppl,cells=cells,pairs=pairs,
                internal_gate=all(min(x['reduction'])>=.10 for x in pairs.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','panel','prior','out'):p.add_argument(arg,type=Path)
    a=p.parse_args();report=audit(a.root,a.panel,a.prior)
    with a.out.open('x') as f:json.dump(report,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
