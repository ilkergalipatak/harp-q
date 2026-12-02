"""Re-audit sample bytes, full-bank geometry and blinded language gates without a GPU."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_ffn_floor import INPUT,MANIFEST,load,read,scope
from audit_gate_table_dev import Q4
from audit_live_funded import check
from audit_midpoint_base import calib_loss
from audit_seven_gains import GATE_Q4
from audit_w2_first import evaluate
from audit_w4_activation import GATE,array
from harpq.channel_bands import LEAF
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import GATE_INPUT,MAPS,PACKED
from harpq.midpoint_base import SELECT
from harpq.physical_cohort import PROMPT_DEV
from harpq.v4_prefix import BOOK,HEAD,decode_body,open_frame,open_table,reprice,tile_coords
from harpq.w4_activation import CATALOG,FIT,distinct_windows


def audit(root,mid,prior,ext,w4,lb,floor,panels=False,physical=False):
    rec=lambda n:json.loads((root/n/'result.json').read_text())
    s=rec('sample');b=rec('bank');scope(s);scope(b)
    book=bytes.fromhex(BOOK);table=open_table(bound_bytes(root/'sample/table.page',BOOK,4096))
    check(s['scope']!=b['scope'] and s['bank']==PACKED and s['book']==b['book']==BOOK and
          sha256_file(root/'sample/samples.frames')==s['samples'],'sample ancestry')
    vpin=b['catalog'];cat=read(root/'bank/catalog.json',vpin,2<<20)
    check(cat['format']=='HQV4BANK1' and cat['book']==BOOK and cat['maps']==MAPS and len(cat['layers'])==32,'bank identity')
    sums={r:np.zeros((2,h),'f8') for r,h in (('up',2),('down',4))};sizes=np.zeros(3,'i8');scopes={s['scope'],b['scope']}
    with (root/'sample/samples.frames').open('rb') as f:
        for i in range(32):
            cm=cat['layers'][str(i)]
            expected=[n*((HEAD.size+36*c+4095)//4096*4096) for n,c in ((112,4096),(32,14336))]
            exp=expected+[112*4*LEAF];check([cm[k] for k in ('up_bytes','down_bytes','joint_bytes')]==exp,'physical lengths')
            sizes+=exp;check(len(cm['pages'])==112 and all(len(p)==6 and all(len(bytes.fromhex(v))==32 for v in p) for p in cm['pages']),'page pins')
            for role,n,m,h in [('up',112,32,2),('down',32,112,4)]:
                name=f'model.layers.{i}.mlp.{role}_proj';rows=s['records'][name]
                for (j,k),v in zip(tile_coords(i,n,m),rows,strict=True):
                    check(v['tile']==[j,k] and v['frames']==[8192]*h,'tile geometry')
                    anc=book;est=np.zeros((128,128),'f4')
                    for t in range(h):
                        raw=f.read(8192);body=open_frame(raw,name,j,k,t,book,anc,128*(36 if t==0 else 34))
                        est+=decode_body(body,128,128,table,t);anc=sha256(raw).digest()
                    err=np.asarray([v['old'],v['new']]);check(np.isfinite(est).all() and err.shape==(2,h)
                        and np.isfinite(err).all() and (err>=0).all(),'invalid tile result')
                    sums[role]+=err
        check(not f.read(1),'trailing sample frames')
    out=dict(weight_error_ratio={k:(a[1]/a[0]).tolist() for k,a in sums.items()},
             parent_up_down_joint_bytes=sizes.tolist(),dictionary_file=4096,optional_bytes_per_token=32*92*LEAF,
             cpu_gpu_same_encodings=s['matching_encodings_of_192'])
    def verify(n,ip):
        r=rec(n);scope(r);check(r['scope'] not in scopes and (r['inputs'],r['manifest'],r['fit'],r['maps'],r['vbank'],r['book'])==
               (ip,MANIFEST,CATALOG,MAPS,vpin,BOOK) and set(r['pins'])=={'v4'},'wrong V4 language run')
        tr=r['routes']['v4'];check(set(tr)==set(NAMES) and all(v==('diag' if n.endswith('gate_proj') else
            [30,30,30,2] if n.endswith('up_proj') else 'paired-v4') for n,v in tr.items()),'changed work')
        scopes.add(r['scope']);return r
    cal=array(w4/'panel/fit.npy',FIT);ids=cal[16:]
    check(sha256(ids[:,:64].astype('<i8').tobytes()).hexdigest()==SELECT,'wrong calibration labels')
    inc=read(mid/'select/result.json','a1cecb60aac0f2cbf44cd9f56227a2864385bc34c87d68cc335c9d74864367a6')
    scope(inc)
    check((inc['inputs'],inc['refit'],inc['maps'],inc['fit'],inc['manifest'])==
          (SELECT,PACKED,MAPS,CATALOG,MANIFEST),'wrong scalar control')
    ctrl=calib_loss(mid/'select','wide30',inc['pins']['wide30'],ids);sr=verify('select',SELECT)
    v=calib_loss(root/'select','v4',sr['pins']['v4'],ids);d=v-ctrl;rel=float(np.expm1(d.mean()));wins=int((d[8:]<0).sum())
    out.update(calibration_relative_ppl_pct=100*rel,wins=wins,calibration_half_delta=[float(t.mean()) for t in (d[:8],d[8:])],
               calibration_ppl=[float(np.exp(x.mean())) for x in (ctrl,v)],
               advance=bool(rel<=-.005 and max(d[:8].mean(),d[8:].mean())<0 and wins>=5))
    if physical:
        witness=load(root/'select/witness.npz',sr['witness'],8<<20);out['physical']={}
        for n in ('operator','faults'):
            op=rec(n);scope(op)
            check(op['scope'] not in scopes and op['score']==sha256_file(root/'select/result.json') and
                  op['vbank']==vpin and op['faults']==(n=='faults') and set(op['rows'])=={str(i) for i in range(32)}
                  and op['cold']==sum(sizes[:2])+32*(32768+4096)+4096,'wrong cold bill or replay identity')
            scopes.add(op['scope']);z=0;errs=[];ok=0
            for i in range(32):
                t=op['rows'][str(i)];rank=witness[f'L{i:02d}_rank'][0,16].tolist()
                check(t['ids']==rank and len(t['errors'])==2 and all(0<=e<2e-5 for e in t['errors']),'different physical projection')
                status='missing' if n=='faults' and i==0 else 'invalid' if n=='faults' and i==17 else 'ok'
                z+=reprice(rank,t['calls'],status);ok+=30*(status=='ok');errs+=t['errors']
            out['physical'][n]=dict(charged_children=z,admitted=ok,cold=op['cold'],max_rel_l2=max(errs))
    if not panels:return out
    check(out['advance'],'language criterion not met');out.update(panels={},improves_both=True)
    dev=array(ext/'model-free/dev.npy',PROMPT_DEV);gate=array(w4/'panel/gate.npy',GATE)
    for a,b in ((cal,dev),(cal,gate),(dev,gate)):distinct_windows(a,b)
    q=read(floor/'q4.json',Q4);gq=read(lb/'gate-q4/result.json',GATE_Q4)
    check(q['panel']==PROMPT_DEV and gq['inputs']==GATE_INPUT,'external panels')
    ledger=Path(__file__).resolve().parents[1]/'docs/evidence/mistral-funded-cost.sha256'
    pins={n:h for h,n in (v.split() for v in ledger.read_text().splitlines())}
    for ph,old,ip,ids,gold in [('dev','ladder',INPUT,dev,np.asarray(q['rows'])),('gate','ladder-gate',GATE_INPUT,gate,evaluate(lb/'gate-q4','q4',gq['output'],gate)[0])]:
        x=verify(ph,ip);c=read(prior/old/'result.json',pins[old+'/result.json'])
        oldloss=evaluate(prior/old,'wide30',c['pins']['wide30'],ids)[0];new=evaluate(root/ph,'v4',x['pins']['v4'],ids)[0]
        u=contrast(new,oldloss);g=contrast(new,gold);out['improves_both'] &= u['upper95_nll']<0
        if ph=='dev':out['external_dev']=g['upper95_pct']<=1
        out['panels'][ph]=dict(ppl=[float(np.exp(v[:,16:].mean())) for v in (oldloss,new,gold)],incumbent=u,external=g)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','mid','prior','ext','w4','lb','floor'):p.add_argument(k,type=Path)
    p.add_argument('--panels',action='store_true');p.add_argument('--physical',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    value=audit(a.root,a.mid,a.prior,a.ext,a.w4,a.lb,a.floor,a.panels,a.physical);raw=json.dumps(value,sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
