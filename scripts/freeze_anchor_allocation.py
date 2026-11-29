"""Offline, outcome-blind panels; the calibration process receives only cal.npy."""
import argparse,json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from harpq.anchor_allocation import stratified
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_mixed import TRAIN_SHA,TEST_SHA
from harpq.mixtral_phase import PANEL
from harpq.mixtral_depth import STARTS
from harpq.upper_holdout import UPPER_PROTOCOL
from harpq.w4_confirmation import PROTOCOL
from harpq.mistral_spec import TOKENIZER_FILES
from prepare_mistral_pilot import checked_git_blob

PLAY='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'


def historical_ranges(a):
    def read(p,h):return json.loads(bound_bytes(p,h,65536))
    w4=read(a.w4,PROTOCOL);upper=read(a.upper,UPPER_PROTOCOL);mlp=read(a.mlp,PANEL)
    ranges=[tuple(v) for v in w4['excluded']]
    for starts,width in [(w4['starts']+upper['starts']+mlp['starts'],65),(STARTS,62),
            ((27864,83640,139417,195194,250970,306747),48),
            (read(a.e6,'88de50f757e301fc029001e7eeceacb193eea58a2bee87f2a456236ce7a8132a')['starts'],38),
            (read(a.replica,'268d3f5a27afac418e7057d2c18fedfa167fa0d3e135a914d1ab497d5ab0567a')['starts'],38)]:
        ranges.extend((s,s+width) for s in starts)
    return ranges


def freeze(a):
    def verify(p,h):
        if sha256_file(p)!=h:raise ValueError(str(p))
    for n,h in TOKENIZER_FILES.items():
        if len(h)==40: checked_git_blob(a.tok/n,h)
        else: verify(a.tok/n,h)
    tok=AutoTokenizer.from_pretrained(a.tok,local_files_only=True,trust_remote_code=False)
    def encode(text): return np.array(tok.encode(text,add_special_tokens=False,truncation=False),dtype='<i8')
    def wiki(p,h):
        verify(p,h);return encode('\n\n'.join(pq.read_table(p,columns=['text'])['text'].to_pylist()))
    train=wiki(a.train,TRAIN_SHA);test=wiki(a.test,TEST_SHA)
    verify(a.play,PLAY);play=encode(a.play.read_text(encoding='utf-8'))
    if (len(train),len(test))!=(2811494,334660):raise ValueError('tokenizer drift')
    ranges=historical_ranges(a)
    c,cal=stratified(train,16,[],[],620301)
    t,wt=stratified(test,64,ranges,[cal],620302)
    p,sh=stratified(play,64,[],[cal,wt],620303)
    a.out.mkdir(mode=0o700);meta={}
    for k,starts,rows,h in [('cal',c,cal,TRAIN_SHA),('wiki',t,wt,TEST_SHA),('play',p,sh,PLAY)]:
        path=a.out/(k+'.npy');np.save(path,rows,allow_pickle=False)
        meta[k]=dict(starts=starts,file=sha256_file(path),corpus=h)
    with (a.out/'seal.json').open('x') as f:json.dump(meta,f,sort_keys=True)
    print(sha256_file(a.out/'seal.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('train','test','play','tok','w4','upper','mlp','e6','replica','out'):p.add_argument(k,type=Path)
    freeze(p.parse_args())
