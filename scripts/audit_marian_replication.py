"""Verify the locked new-segment workers. Only the WSL scorer needs reference text."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from audit_marian_bands import GPU,SEAL,read,require
from audit_marian_encoder_host import manifests
from audit_marian_static import FIXED
from audit_marian_wmt_teacher import CAL
from freeze_marian_replication import save,tokenizer
from harpq.integrity import sha256_file
from harpq.marian_band_cache import FRAME_PAIR
from harpq.marian_cache_clock import policy_cost
from harpq.marian_capacity import validate_admission
from harpq.marian_encoder_device import clock_witness
from harpq.marian_encoder_host import ttft_pass
from harpq.marian_encoder_stream import layout,shapes
from harpq.marian_full_stream import ME1,META
from harpq.marian_generate import cap
from harpq.marian_replication import FREE,PANEL,TEACHER,arm,bill,checked_view
from harpq.marian_translation_clock import endpoints,intervals
from harpq.mixtral_wsl import verify_admission
from harpq.wmt_chrf import paired_chrf,score,stats
from harpq.wmt_panel import paired

MATRICES='66d249df285d11c1e7e42178d3b7e13f0571298a4c8c615f279995b4fcfb20fe'


def numeric(root,assets,spm):
    panel=read(root/'inputs/panel.json',PANEL)['rows']
    tok=tokenizer(assets,spm);pins=sha256_file(root/'quality/periods.sha256')
    workers=manifests(root/'quality',pins,4)
    tables={}
    for label,w in zip(('folded','dynamic'),workers[:2],strict=True):
        values=[]
        for r,g in zip(w['rows'],panel,strict=True):
            require(r['id']==g['id'],'wrong generated segment')
            hyp=tok.decode(r['ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False,use_source_tokenizer=False)
            values.append(stats(hyp,g['target']).tolist())
        tables[label]=values
    return dict(panel=PANEL,quality=pins,documents=[[g['id'],g['doc']] for g in panel],tables=tables)


def worker(w,i,clock,views,meta,matrix,previous,scopes,boot):
    folded,teacher,kept,order=arm(i,clock,256)
    rows=views[teacher];_,n,b=layout(shapes());steps=0;ptr=None;io=[0,0];enc=[0,0];canon=[None]*256
    verify_admission(GPU,w['idle'])
    require((w['gpu'],w['meta'],w['vocab'],w['me1'],w['period'],w['view'],w['torch'],w['cuda'])==
            (GPU,META,meta['vocab'],ME1,i,TEACHER if teacher else FREE,'2.7.1+cu126','12.6')
            and (w['study'],w['teacher'],w['folded'],w['mode'],w['policy'],w['retained_block'])==
            ('clock' if clock else 'quality',teacher,folded,'stream','bypass',1 if kept else None),'worker identity')
    require(previous<=w['start']<w['ready']<w['end'] and boot in (None,w['boot']) and w['scope'].startswith('run-')
            and w['scope'] not in scopes and w['cap']==4<<30 and w['swap']==0 and 0<w['host_peak']<=w['cap'],
            'incorrect process isolation');scopes.add(w['scope'])
    validate_admission(w['proof'],320<<20,len(w['rows']),len(order))
    require(w['arenas']==[[b+4095,n]]*len(order) and w['retained']==3*b+4095 and
            (w['peak'],w['reserved'])==(w['proof']['peak'],w['proof']['reserved']),'incorrect backing')
    expected=[dict(layer=i,band=k,extent=[[k*FRAME_PAIR,FRAME_PAIR]],matrix_sha=h,matrix_h2d=512*2048*4)
              for i,(k,h) in enumerate(zip(FIXED,matrix['matrix_sha'],strict=True))] if folded else []
    require(w['admissions']==expected,'wrong admitted matrix or transfer')
    last=w['ready']
    for j,(idx,r) in enumerate(zip(order,w['rows'],strict=True)):
        ref=rows[idx];ids=r['ids'];size=len(ids)
        require(r['id']==ref['id'] and size and all(type(t)==int and 0<=t<58101 for t in ids),'wrong token/ID')
        if teacher:
            require(not r['capped'] and size==len(ref['tgt'])==len(r['loss']) and
                    all(math.isfinite(t) and t>=0 for t in r['loss']),'teacher NLLs')
        else:
            limit=cap(len(ref['src']))
            require(0 not in ids[:-1] and r['capped']==(ids[-1]!=0) and size<=limit
                    and (not r['capped'] or size==limit),'incorrect EOS/cap')
        if not clock:
            hashes=[r['hidden']]
            if not teacher:
                require(len(r['scores'])==size,'incomplete scores');hashes+=r['scores']
            require(all(len(bytes.fromhex(h))==32 for h in hashes),'incorrect digest')
        ptr,blocks=clock_witness(r,j,kept,ptr,n,b)
        charge=bill(r,folded);steps+=size
        require(not r['target_reads'] and r['guest']>=sum(f for _,f,_ in blocks)+charge[0],'incorrect I/O')
        timing=intervals(r['begin'],r['emissions'],size)
        require(last<=r['begin']<r['emissions'][-1]<=w['end'],'incorrect time bounds');last=r['emissions'][-1]
        if clock and j<2:continue
        for z in range(2):
            enc[z]+=sum(x[1+z] for x in blocks);io[z]+=charge[z]
        canon[idx]=timing
    require(w['unpack_calls']==(0 if folded else 6*steps),'unaccounted decoder calls')
    return canon,dict(encoder_file_h2d=enc,decoder_file_h2d=io,peak=w['peak'],reserved=w['reserved'],
                      host_peak=w['host_peak'],setup_ms=(w['ready']-w['start'])/1e6)


def audit(root,witness_pin,include_clocks):
    witness=read(root/'numeric.json',witness_pin);f=root/'quality'
    views={t:checked_view(read(root/'inputs'/name,p),t) for t,name,p in
           [(True,'teacher.json',TEACHER),(False,'free.json',FREE)]}
    require(views[False]==[{k:r[k] for k in ('id','src')} for r in views[True]],'mismatched views')
    ids=[r['id'] for r in views[True]];lens=[len(r['tgt']) for r in views[True]]
    docs=[d for _,d in witness['documents']]
    require(ids==[i for i,_ in witness['documents']] and len(set(docs))==59 and sum(lens)==12851
            and witness['panel']==PANEL,'wrong new segments')
    matrix=read(root/'matrices.json',MATRICES);meta=read(f/'meta.json',META)
    require((matrix['core'],matrix['cal'],matrix['fixed'])==(SEAL,CAL,FIXED),'wrong matrix oracle')
    qual=manifests(f,witness['quality'],4)
    scopes=set();boot=None;last=0;cells=[]
    for i,w in enumerate(qual):
        _,cell=worker(w,i,False,views,meta,matrix,last,scopes,boot)
        last=w['end'];boot=w['boot'];cells.append(cell)
    require(all([r['hidden'] for r in w['rows']]==[r['hidden'] for r in qual[0]['rows']]
                for w in qual[1:]),'different encoder outputs')
    a,b=(w['rows'] for w in qual[:2]);tables=witness['tables'];by={}
    for idx,k in enumerate(('folded','dynamic')):
        losses=[sum(r['loss']) for r in qual[3-idx]['rows']];w=qual[idx]['rows']
        table=np.asarray(tables[k])
        require(table.shape==(256,6,3) and table.dtype.kind in 'ui' and np.min(table)>=0 and
                np.all(table[:,:,2]<=np.minimum(table[:,:,0],table[:,:,1])),'invalid chrF counts')
        by[k]=dict(nll=sum(losses)/sum(lens),chrf2=float(score(table.sum(0))),generated=sum(len(r['ids']) for r in w),
                   capped=sum(r['capped'] for r in w))
    require(np.array_equal(np.asarray(tables['dynamic'])[:,:,1],np.asarray(tables['folded'])[:,:,1]),'changed references')
    nll=paired(docs,lens,*[[sum(r['loss']) for r in w['rows']] for w in qual[2:]])
    chrf=paired_chrf(docs,tables['dynamic'],tables['folded'])
    out=dict(panel=PANEL,ledger=witness['quality'],numeric=witness_pin,quality_cells=cells,by=by,nll=nll,chrf=chrf,
             same_translations=sum(x['ids']==y['ids'] for x,y in zip(a,b,strict=True)),
             quality_pass=nll['upper95_nll']<0 and chrf['lower95']>0)
    if not include_clocks:return out
    clocks=root/'clock';pin=sha256_file(clocks/'periods.sha256');runs={};clock_cells=[]
    for i,w in enumerate(manifests(clocks,pin,8)):
        folded,_,kept,order=arm(i,True,256)
        canonical,cell=worker(w,i,True,views,meta,matrix,last,scopes,boot)
        gold=a if folded else b
        fields=('ids','capped','resident_calls') if folded else ('ids','capped','bands','sources','ranges_sha','file_h2d')
        for idx,r in zip(order,w['rows'],strict=True):
            require(all(r[k]==gold[idx][k] for k in fields),'changed timed history or read plan')
        runs.setdefault((folded,kept),[]).append(canonical)
        last=w['end'];clock_cells.append(cell)
    metrics={}
    for folded,label in ((True,'folded'),(False,'dynamic')):
        result=endpoints(runs[folded,False],runs[folded,True],docs)
        for v in result.values():v['control']=v.pop('resident');v['candidate']=v.pop('stream')
        metrics[label]=result
    return dict(**out,clock_ledger=pin,clock_cells=clock_cells,metrics=metrics,
                joint_ttft=ttft_pass([v['ttft'] for v in metrics.values()]),
                dynamic_vs_folded_G_sentence=policy_cost(runs[True,True],runs[False,True],docs,teacher=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--numeric',nargs=2,type=Path,metavar=('ASSETS','SPM'))
    p.add_argument('--witness-sha');p.add_argument('--clocks',action='store_true');a=p.parse_args()
    if a.numeric:print(save(a.root/'numeric.json',numeric(a.root,*a.numeric)))
    else:print(json.dumps(audit(a.root,a.witness_sha,a.clocks),sort_keys=True,allow_nan=False))
