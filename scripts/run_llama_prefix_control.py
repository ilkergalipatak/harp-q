"""Run mmap CPU/GPU layer offload and the resident-GPU control on identical frozen IDs."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from harpq.integrity import sha256_file
from harpq.scaling import conventional_row

PROTOCOL='9681bdb9e7091b160c159d34de9e7bcc8394e9bbd9f3bb3ee3f367c14e4ae82d'


def run(a):
    p=a.signal/'inputs/protocol.json'
    f=a.signal/'inputs/fit.npy'
    if sha256_file(p)!=PROTOCOL or sha256_file(f)!=json.loads(p.read_text())['phases']['fit']['sha256']:
        raise ValueError('unexpected calibration window')
    ids=np.load(f,allow_pickle=False)[0,:128].tolist()
    if not a.replay:a.output.mkdir(mode=0o700)
    rows=[]
    for length in (16,32,64,128):
        for layers in ((2,33) if length in (16,64) else (33,2)):
            prefix=ids[:length]
            payload=' '.join(map(str,prefix))
            log=a.output/f'layers{layers}-p{length}.log'
            events=log.with_suffix('.events')
            if not a.replay:
                launch=time.monotonic_ns()
                r=subprocess.run([a.exe,a.gguf,str(layers),str(length),str(launch)],
                                 input=payload,text=True,capture_output=True)
                log.write_text(r.stderr);events.write_text(r.stdout)
                r.check_returncode()
                if r.stdout.splitlines()[0].split()[2]!=str(launch):raise ValueError('wrong launch timestamp')
            row=conventional_row(prefix,layers,events.read_text(),log.read_text())
            row.update(log_sha256=sha256_file(log),events_sha256=sha256_file(events))
            rows.append(row)
            print(length,layers,row['launch_to_token_ns']/1e9,row['tokens'],flush=True)
    gguf=sha256_file(a.gguf)
    if gguf!='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32':
        raise ValueError('unrecognized quantized model')
    with (a.result or a.output/'report.json').open('x') as out:
        json.dump(dict(rows=rows,gguf=gguf,exe=sha256_file(a.exe),protocol=PROTOCOL),out,sort_keys=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('signal','exe','gguf','output'):p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--replay',action='store_true')
    p.add_argument('--result',type=Path)
    run(p.parse_args())
