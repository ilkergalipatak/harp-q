"""Validate the named CLI smoke captures; these are correctness checks, not timing runs."""
import argparse
import json
from pathlib import Path


def verify(root):
    def read(name): return json.loads((root/('custom-'+name+'.json')).read_text())
    tiny, serial, mist = (read(n) for n in ('tiny-8','tiny-1','mistral'))
    if not (tiny['prompt_tokens']>8 and tiny['prompt_tokens']==serial['prompt_tokens'] and
            tiny['prompt_groups']==[min(8,tiny['prompt_tokens']-i) for i in range(0,tiny['prompt_tokens'],8)]
            and serial['prompt_groups']==[1]*tiny['prompt_tokens'] and
            0<len(tiny['token_ids'])<=4 and tiny['token_ids']==serial['token_ids']
            and tiny['continuation']==serial['continuation'] and tiny['traffic']['decode']==serial['traffic']['decode']
            and tiny['traffic']['prompt']['ssd_physical']<serial['traffic']['prompt']['ssd_physical']):
        raise ValueError('custom TinyLlama text parity or packet reduction failed')
    if not (mist['model']=='mistral' and mist['prompt_groups']==[4] and
            mist['token_ids']==[272,3607,354,272] and mist['traffic']['prompt']['ssd_physical']==3795845120):
        raise ValueError('pinned Mistral text generation failed')
    return dict(tiny_input=tiny['prompt_tokens'],tiny_groups=tiny['prompt_groups'],
                tiny_ids=tiny['token_ids'],mistral_ids=mist['token_ids'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(verify(p.parse_args().root)))
