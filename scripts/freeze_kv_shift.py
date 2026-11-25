"""Freeze calibration and unopened confirmation inputs; no model execution."""
import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from audit_compact_budget import read,bound,require
from freeze_mistral_interactions import OLD_PROTOCOL
from harpq.integrity import sha256_file
from harpq.kv_shift import starts
from harpq.mistral_mixed import TRAIN_SHA,TEST_SHA
from harpq.mistral_quality import RECEIPT_SHA
from run_mistral_interactions import PROTOCOL as INTER
from run_mistral_signal import PROTOCOL as SIG
from run_mistral_pilot import save


def freeze(a):
    root=a.pilot/'full';r=read(bound(root/'receipt.json',RECEIPT_SHA))
    for name,h in r['tokenizer_sha256'].items():bound(root/name,h)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    mixed=read(bound(a.mixed/'inputs/protocol.json',OLD_PROTOCOL))['splits']
    others=[read(bound(d/'inputs/protocol.json',h))['phases'] for d,h in ((a.interactions,INTER),(a.signal,SIG))]
    a.out.mkdir(mode=0o700);meta={};seen=set()
    for phase,split,data,h in [('cal','train',a.train,TRAIN_SHA),('confirm','test',a.test,TEST_SHA)]:
        ids=tok.encode('\n\n'.join(pq.read_table(bound(data,h),columns=['text'])['text'].to_pylist()),
                       add_special_tokens=False,truncation=False)
        require(len(ids)==mixed[split]['corpus_tokens'],'tokenizer drift')
        old=list(mixed[split]['starts'])+[s for dic in others for v in dic.values() if v['split']==split for s in v['starts']]
        ss=starts(len(ids),old);w=np.array([ids[s:s+65] for s in ss],dtype='<i8')
        rows=set(map(bytes,w));require(w.shape==(32,65) and len(rows)==32 and not rows&seen,'duplicate inputs')
        seen.update(rows);file=a.out/(phase+'.npy');np.save(file,w,allow_pickle=False)
        meta[phase]=dict(split=split,data=h,ids=sha256_file(file),count=len(ids),starts=ss,excluded=old)
    save(a.out/'protocol.json',dict(receipt=RECEIPT_SHA,prior=[OLD_PROTOCOL,INTER,SIG],phases=meta))
    print({k:v['ids'] for k,v in meta.items()},sha256_file(a.out/'protocol.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pilot','mixed','interactions','signal','train','test','out'):p.add_argument('--'+k,type=Path,required=True)
    freeze(p.parse_args())
