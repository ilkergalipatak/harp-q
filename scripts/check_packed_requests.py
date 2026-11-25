"""Read actual CLI lines through a pipe; replay cold/warm traffic against old single-request runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
from harpq.integrity import sha256_file

SKY='The sky is'
LONG='A research team tested two ways to load language model weights from disk.'


def check(a):
    read=lambda p:json.loads(p.read_text())
    if not a.replay:a.output.mkdir(mode=0o700)
    result={}
    for model,prompts,assets in [('tiny',[SKY,LONG,SKY],a.tiny),('mistral',[SKY,SKY],a.mistral)]:
        capture=a.output/(model+'.json')
        if not a.replay:
            cmd=[sys.executable,str(Path(__file__).with_name('generate_packed.py')),'--model',model,
                 '--assets',str(assets),'--library',str(a.library),'--stream']
            for prompt in prompts:cmd+=['--prompt',prompt]
            started=time.monotonic_ns();events=[]
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as child:
                for line in child.stdout:
                    arrived=time.monotonic_ns()
                    events.append([arrived,json.loads(line)])
                if child.wait():raise RuntimeError('streaming child failed')
            with capture.open('x') as f:json.dump(dict(launch=started,events=events),f)
        v=read(capture);ev=v['events']
        if len(ev)!=5*len(prompts) or not v['launch']<ev[0][0] or any(
                b[0]<=a[0] for a,b in zip(ev,ev[1:])):raise ValueError('invalid output event sequence')
        old=read(a.previous/(model+'-split-group')/'report.json')
        cold=old['steps'][0]['counts'];warm=old['steps'][1]['counts']
        records=[]
        for i,prompt in enumerate(prompts):
            chunk=ev[5*i:5*i+5];done=chunk[-1][1]
            ids=old['tokens'] if prompt==SKY else read(a.previous/'custom-tiny-8.json')['token_ids']
            if done.get('event')!='done' or done['request']!=i or [e for _,e in chunk[:4]]!=[
                    dict(event='token',request=i,position=j+1,id=k) for j,k in enumerate(ids)]:
                raise ValueError('changed greedy output or event order')
            u=done['result'];widths=[4] if prompt==SKY else [8,7]
            expected=Counter(cold if i==0 else warm)
            for _ in widths[1:]:expected.update(warm)
            if (u['token_ids']!=ids or u['prompt_groups']!=widths or u['model']!=model or
                    u['prefix']!=2 or u['budget']!='split' or u['traffic']['prompt']!=expected or
                    u['traffic']['decode']!={k:3*v for k,v in warm.items()}):
                raise ValueError('incorrect packet reuse across requests')
            origin=ev[5*i-1][0] if i else v['launch']
            records.append(dict(token_ids=ids,first_visible_s=(chunk[0][0]-origin)/1e9,
                                prompt_ssd_bytes=expected['ssd_physical'],prompt_gpu_hits=expected['gpu_hits']))
        result[model]=dict(requests=records,transcript=sha256_file(capture))
    with a.result.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
    print('separate KV, persistent weights, live token receipts:',result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tiny','mistral','library','previous','output','result'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--replay',action='store_true')
    check(p.parse_args())
