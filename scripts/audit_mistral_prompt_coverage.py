"""Replay selected down bodies from three sealed CUDA prompts. No simulation of a new model run."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from harpq.integrity import sha256_file
from harpq.mc1_band_queue_receipts import ranges
from harpq.mc1_prefill_union import prefix_coverage


def replay(first,rank):
    client=read(first/'p0/client.json','5ce1abd12d436ab4137cf8f21862f5d63be9d106c14b5f68caf04a1b0c2feb80')
    runs=[('fit',first/'p0/learned-prompt-union',client['result']),
          ('dev0',rank/'r0-2E/free-learned','074650243ac418f1a1a86c906167b11af84922878a8bda19d3e5bf672ab1fef2'),
          ('dev32',rank/'r32-2E/free-learned','5a0f537327297101e5de32da693db134caba5ccfbb533e3f58c797ed4580ce19')]
    panel={};prompts=set()
    for name,d,pin in runs:
        r=read(d/'result.json',pin);f=d/'outputs.npz';require(sha256_file(f)==r['out'],'rank pin')
        with np.load(f,allow_pickle=False) as z:down=z['down']
        n=16 if name=='fit' else 64
        require(down.shape==(n,32,112) and len(r['steps'])==n-15 and r['steps'][0]['count']==16,'wrong cohort')
        prompts.add(tuple(r['inputs'][:16]));route=down[:16];curve=prefix_coverage(route,224)
        groups=r['steps'][0]['groups'];require(len(groups)==32,'missing layer')
        for i,g in enumerate(groups):
            ids=np.unique(route[:,i]).tolist()
            require(g['layer']==i and g['reads']==[[0,12288],*ranges(ids)],'16-token union differs from reads')
        total=sum(b for g in groups for _,b in g['reads'])
        require(total==32*12288+65536*curve[-1],'wrong physical file bill')
        decode=[]
        for pos,s in enumerate(r['steps'][1:],16):
            require(s['start']==pos and s['count']==1 and len(s['down'])==32,'wrong decode position')
            count=prefix_coverage(down[pos:pos+1],224)[0]
            for ids,(reads,nb,h2d) in zip(down[pos],s['down'],strict=True):
                expected=ranges(sorted(ids.tolist()));require((reads,nb,h2d)==(len(expected)+1,12288+112*65536,
                        4096+112*65536),'wrong decode bill')
            decode.append(count)
        panel[name]=dict(bodies=curve,actual_prefill_bytes=total,decode_tokens=len(decode),
                         distinct_per_decode=sorted(set(decode)))
    require(len(prompts)==3,'repeated prompt')
    return dict(available_down_bodies=7168,panels=panel)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('first',type=Path);p.add_argument('rank',type=Path)
    a=p.parse_args();print(json.dumps(replay(a.first,a.rank),sort_keys=True))
