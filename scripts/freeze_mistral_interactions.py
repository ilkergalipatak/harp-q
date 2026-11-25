"""Bind fresh search/gate/confirmation text to the verified Mistral pilot."""
import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from harpq.integrity import sha256_file
from harpq.mistral_interactions import windows
from harpq.mistral_mixed import TRAIN_SHA,TEST_SHA
from harpq.mistral_quality import RECEIPT_SHA
from mistral_mixed_inputs import load_ids
from run_mistral_pilot import read,save

OLD_PROTOCOL='02f6f11509e7fe9855d9a772e2218862e9823e4f03ffa2ad1af6581ed52e94f0'
OLD_PLAN='b4ad4b6f214b82c10364f83577cdb054cd392731ea7baa64d0a45b35bb8c93d2'


def freeze(pilot,prior,train,test,out):
    receipt=pilot/'full/receipt.json'
    if (sha256_file(receipt)!=RECEIPT_SHA or sha256_file(prior/'inputs/protocol.json')!=OLD_PROTOCOL
            or sha256_file(prior/'plan.json')!=OLD_PLAN):raise ValueError('unrecognized model or prior experiment')
    for name,h in read(receipt)['tokenizer_sha256'].items():
        if sha256_file(pilot/'full'/name)!=h:raise ValueError('tokenizer hash mismatch')
    old=read(prior/'inputs/protocol.json')['splits']
    tok=AutoTokenizer.from_pretrained(pilot/'full',local_files_only=True)
    seen={row.tobytes() for s in ('train','test') for row in load_ids(prior/'inputs',s)}
    out.mkdir(mode=0o700);protocol={}
    for split,path,h,phases in [('train',train,TRAIN_SHA,['search','gate']),('test',test,TEST_SHA,['confirm'])]:
        if sha256_file(path)!=h:raise ValueError('changed corpus')
        ids=tok.encode('\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist()),
                       add_special_tokens=False,truncation=False)
        excluded=list(old[split]['starts'])
        if len(ids)!=old[split]['corpus_tokens']:raise ValueError('changed tokenization')
        for phase in phases:
            starts,w=windows(ids,phase,excluded);excluded.extend(starts)
            contents={row.tobytes() for row in w}
            if len(contents)!=len(starts) or contents & seen:raise ValueError('duplicate ID sequence')
            seen.update(contents);name=out/(phase+'.npy');np.save(name,w,allow_pickle=False)
            protocol[phase]=dict(starts=starts,ids_sha256=sha256_file(name),split=split,data_sha256=h)
    save(out/'protocol.json',dict(phases=protocol,receipt_sha256=RECEIPT_SHA,prior_plan=OLD_PLAN,
                                  prior_protocol=OLD_PROTOCOL))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('pilot','prior','train','test','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();freeze(a.pilot,a.prior,a.train,a.test,a.output)
