"""Write a new source-only and teacher panel in an otherwise fresh directory, without inference."""
import argparse
import json
from pathlib import Path
import sys
from audit_marian_bands import read,require
from audit_marian_wmt_teacher import PANEL
from harpq.integrity import sha256_file
from harpq.marian_assets import FILES,verify_asset
from harpq.marian_replication import unseen
from harpq.publication_assets import WMT
from harpq.wmt_panel import select

AUTHORED='43075b92eec80aa0114c8ecc936a10f2fd2ce37096ce23480f60b4ade68c850b'


def save(path,obj):
    with path.open('x') as f:json.dump(obj,f,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return sha256_file(path)


def tokenizer(assets,spm):
    sys.path.append(str(spm))
    from transformers import MarianTokenizer
    for k,v in FILES.items():
        if k!='pytorch_model.bin':verify_asset(assets/k,*v)
    return MarianTokenizer.from_pretrained(assets,local_files_only=True)


def freeze(raw,assets,spm,original,authored,out):
    old=read(original,PANEL);a=read(authored,AUTHORED)
    tok=tokenizer(assets,spm);contents=verify_asset(raw,*WMT[2]['en-de_DE.jsonl'])
    def encode(s,target):
        ids=(tok(text_target=s) if target else tok(s)).input_ids
        require(ids[-1]==tok.eos_token_id,'missing EOS');return ids
    rows,counts=select([json.loads(l) for l in raw.read_text().splitlines()],encode,take=old['counts']['eligible'])
    require((old['source'],old['revision'],old['counts'],old['rows'])==
            (contents,WMT[1],counts,rows[:256]),'original panel was not reproduced')
    new=unseen(rows,old['rows'],a['cal']+a['test']);out.mkdir(mode=0o700)
    panel=save(out/'panel.json',dict(rows=new,original=PANEL,source=contents,authored=AUTHORED))
    pins={}
    for name,keys in [('free',('id','src')),('teacher',('id','src','tgt'))]:
        pins[name]=save(out/(name+'.json'),dict(panel=panel,rows=[{k:r[k] for k in keys} for r in new]))
    docs={r['doc'] for r in new}
    return dict(**pins,panel=panel,documents=len(docs),shared_documents=len(docs & {r['doc'] for r in old['rows']}),
                segments=len(new),targets=sum(len(r['tgt']) for r in new),source=contents)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','assets','spm','original','authored','out'):p.add_argument(k,type=Path)
    print(json.dumps(freeze(**vars(p.parse_args())),sort_keys=True))
