"""Launch only the four registered 2 GiB production histories; BF16, labels and other gates hidden."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from audit_qcompact import GPU,LIB,MANIFEST
from audit_qscan import LIB as QUEUE
from harpq.down_generation import PACK,FUSED
from harpq.integrity import sha256_file
from harpq.layer_replay import verify_replication_env
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import FIT,PHYSICAL,catalog,jobs,stage_sources
from harpq.mistral_spec import names
from harpq.physical_cohort import PROMPT_DEV
from harpq.qresident import INDEX
from screen_k_attest import CRC


def launch(a):
    verify_replication_env(os.environ)
    if os.environ['CUDA_VISIBLE_DEVICES']!=GPU:raise ValueError('wrong GPU')
    check=json.loads(bound_bytes(a.gate/'physical/raw.json',PHYSICAL,65536))
    fit=a.gate/'build-out/pack';catalog(fit/'manifest.json',MANIFEST)
    packs=a.original;mc1=a.down/'pack';group=a.swap/'grouped'
    dlib=a.down/'fused-v1/build/native/cuda/libharpq_mistral_cell_fused.so'
    row=a.prior/'rows.sha';queue=a.prior/'leaf-queue.so';maps=a.lang/'fit/maps.npz';probe=a.swap/'probe/result.json'
    if (check['scalars']!=2293760 or check['pack']!=FIT or
        [sha256_file(v) for v in (row,queue,a.kernel,a.crc,dlib,mc1/'manifest.json')]!=[INDEX,QUEUE,LIB,CRC,FUSED,PACK]):
        raise ValueError('unqualified component')
    ids=np.load(BytesIO(bound_bytes(a.panel,PROMPT_DEV,65536)),allow_pickle=False)
    mats=json.loads(bound_bytes(packs/'manifest.json',MANIFEST,1<<20))['matrices']
    if set(mats)!=names(True)[0] or ids.dtype!=np.int64 or ids.shape!=(64,65):raise ValueError('inventory')
    roots=dict(original=packs,mc1=mc1,group=group,fit=fit)
    src=Path(__file__).resolve().parents[1]
    for i,arm in jobs():
        out=a.work/f'r{i:02}-{arm}';out.mkdir(mode=0o700);(out/'tmp').mkdir()
        cmd=['systemd-run','--user','--quiet','--scope','-p','MemoryMax=2G','-p','MemorySwapMax=0','--',
             'bwrap','--ro-bind','/','/','--dev-bind','/dev','/dev','--proc','/proc','--tmpfs',a.root,'--unshare-net']
        for path in (src,Path(sys.prefix),a.root/'lib',a.crc,a.shared,maps,probe,packs/'manifest.json',dlib,a.kernel,group,row,queue):
            cmd.extend(('--ro-bind',path,path))
        cmd.extend(('--ro-bind',mc1/'manifest.json',packs/'mc1.json'))
        if arm=='fit':cmd.extend(('--ro-bind',fit/'manifest.json',packs/'gates.json'))
        for n in mats:
            for root,leaf in stage_sources(n,arm):
                cmd.extend(('--ro-bind',roots[root]/leaf,packs/leaf))
        locks=Path.home()/'.cache/harpq-gpu-locks'
        cmd.extend(('--bind',out,out,'--bind',locks,locks,'--chdir',src,'--','/usr/bin/python3','scripts/micro_scope.py',
                    '2',out,'--teacher64',sys.executable,'-u','scripts/qcompact_device.py',packs,a.shared,maps,probe,
                    a.crc,a.swap/'panels/wiki.npy',a.swap/'panels/play.npy',out,group,a.kernel,'small','scan','0',
                    '--host-study','--micro','--leaf-queue',queue,'--host-gib','2','--placement','row','--row-index',row,
                    '--teacher64','--layer-prefill','--mc1-down-kernel',dlib,'--mc1-selector','dynamic-retain',
                    '--development-gates',arm))
        print('starting',out.name,flush=True)
        with (out/'worker.log').open('x') as f:
            subprocess.run(cmd,input=' '.join(map(str,ids[i,:64])).encode(),stdout=f,stderr=subprocess.STDOUT,
                           check=True,timeout=2700,env=dict(os.environ,TMPDIR=str(out/'tmp')))
        print('completed',out.name,sha256_file(out/'result.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','root','original','down','swap','lang','shared','kernel','crc','gate','prior','panel'):
        p.add_argument(k,type=Path)
    launch(p.parse_args())
