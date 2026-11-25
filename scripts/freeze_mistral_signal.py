"""Freeze new signal windows with no inference; exclude both earlier experiments."""
import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from harpq.integrity import sha256_file
from harpq.mistral_mixed import TRAIN_SHA,TEST_SHA
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_signal import slices
from freeze_mistral_interactions import OLD_PROTOCOL
from run_mistral_interactions import PROTOCOL as INTERACTION_PROTOCOL
from run_mistral_pilot import read,save


def freeze(pilot,mixed,interactions,train,test,out):
    r=pilot/'full/receipt.json'
    if (sha256_file(r)!=RECEIPT_SHA or sha256_file(mixed/'inputs/protocol.json')!=OLD_PROTOCOL or
            sha256_file(interactions/'inputs/protocol.json')!=INTERACTION_PROTOCOL):raise ValueError('wrong sources')
    for name,h in read(r)['tokenizer_sha256'].items():
        if sha256_file(pilot/'full'/name)!=h:raise ValueError('changed tokenizer')
    tok=AutoTokenizer.from_pretrained(pilot/'full',local_files_only=True)
    old=read(mixed/'inputs/protocol.json')['splits'];more=read(interactions/'inputs/protocol.json')['phases']
    seen=set();out.mkdir(mode=0o700);meta={}
    for root,entries in ((mixed,old),(interactions,more)):
        for k,v in entries.items():
            f=root/'inputs'/(k+'.npy')
            if sha256_file(f)!=v['ids_sha256']:raise ValueError('changed old windows')
            seen.update(row.tobytes() for row in np.load(f,allow_pickle=False))
    for split,path,h,phases in [('train',train,TRAIN_SHA,('fit','gate')),('test',test,TEST_SHA,('confirm',))]:
        if sha256_file(path)!=h:raise ValueError('wrong corpus')
        text='\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())
        ids=tok.encode(text,add_special_tokens=False,truncation=False)
        if len(ids)!=old[split]['corpus_tokens']:raise ValueError('tokenization drift')
        excluded=list(old[split]['starts'])+[i for v in more.values() if v['split']==split for i in v['starts']]
        for phase in phases:
            starts,a=slices(ids,phase,excluded);excluded.extend(starts)
            rows={row.tobytes() for row in a}
            if len(rows)!=32 or rows & seen:raise ValueError('repeated window')
            seen.update(rows);f=out/(phase+'.npy');np.save(f,a,allow_pickle=False)
            meta[phase]=dict(split=split,starts=starts,sha256=sha256_file(f),data_sha256=h)
    save(out/'protocol.json',dict(receipt=RECEIPT_SHA,phases=meta,interaction=INTERACTION_PROTOCOL,mixed=OLD_PROTOCOL))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('pilot','mixed','interactions','train','test','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();freeze(a.pilot,a.mixed,a.interactions,a.train,a.test,a.output)
